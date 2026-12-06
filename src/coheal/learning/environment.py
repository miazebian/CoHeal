"""Two-role cooperative environment with timed authoritative transitions."""

from copy import deepcopy
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from math import fsum, isfinite

from coheal.core.dependencies import operationally_available
from coheal.learning.observation import ROLES, UNKNOWN, Command, LocalView, available, bind, local_view
from coheal.learning.resource_observation import Advertisement, AdvertisementSettings, QUOTE_FIELDS, UNKNOWN_QUOTE
from coheal.simulation.delivered_observation import delivered_view, publish_local_reports
from coheal.simulation.messages import Message, MessageBus, MessageSettings
from coheal.reconstruction.evaluate import evaluate_reconstruction
from coheal.simulation.actions import ActivateRoute, AssignRelay, ReassignTask, Reconstruct, apply_action
from coheal.simulation.failures import apply_failure
from coheal.simulation.state import SimulationState
from coheal.simulation.timeline import Durations, MissionService, TimedCommand, TimedFailure

ACTIONS = ("NOOP", "ACTIVATE_ROUTE", "ASSIGN_RELAY", "REASSIGN_TASK")


@dataclass(frozen=True)
class RewardWeights:
    mission: float = 1
    links: float = 1
    restoration: float = 1
    energy: float = 1
    communication: float = 1
    rejection: float = 1
    outage: float = 0

    def __post_init__(self) -> None:
        if any(not isfinite(value) or value < 0 for value in vars(self).values()):
            raise ValueError("Reward weights must be finite and nonnegative")


@dataclass(frozen=True)
class Pending:
    due: float
    action: Command | Reconstruct
    locks: frozenset[tuple[str, object]]
    communication_bytes: int


def _liveness_view(view: LocalView, role_id: str) -> LocalView:
    """The same delivered evidence, but the acting role's own prerequisites are
    dropped: it counts as operational whenever its host is alive and reporting
    and its process is enabled (a liveness check, no dependency graph)."""
    projected = view.projected
    instance = projected.instances[role_id]
    stripped = replace(instance, role=replace(instance.role, required_functions=(),
                                              required_communication_targets=()))
    host = instance.role.host
    alive = (instance.role.enabled and host in view.reporters
             and projected.network.is_operational(host))
    if view.operational == 0.0:
        operational = 0.0
    elif alive:
        operational = 1.0
    else:
        operational = view.operational if view.operational != 1.0 else UNKNOWN
    return LocalView(replace(projected, instances={**projected.instances, role_id: stripped}),
                     view.reporters, view.task_status, operational)


class RecoveryEnvironment:
    """One-second joint decisions; the episode ends at the fixed horizon."""

    def __init__(
        self, initial: SimulationState,
        catalog: dict[str, tuple[ActivateRoute, AssignRelay, ReassignTask]],
        services: tuple[MissionService, ...],
        essential_links: tuple[tuple[str, str], ...],
        *, horizon: int,
        failures: tuple[TimedFailure, ...] = (),
        seed_attempts: tuple[TimedCommand, ...] = (),
        ai_health: dict[str, float] | None = None,
        durations: Durations = Durations(),
        weights: RewardWeights = RewardWeights(),
        action_profiles: dict[str, tuple[float, int]] | None = None,
        resource_aware: bool = False,
        advertisements: AdvertisementSettings | None = None,
        policy_bootstrap: Callable[[Reconstruct, SimulationState, float], dict] | None = None,
        telemetry: MessageSettings | None = None,
        mask_mode: str = "dependency",
        operational_feature: str | None = None,
        stale_claim_timeout: float = 0.0,
        resource_fields: tuple[str, ...] = (),
    ) -> None:
        """``stale_claim_timeout`` (seconds, 0 = original instant rejection): a
        command issued by a role that is NOT operationally available (its host
        is dead or one of its own prerequisites is unmet) gets no reply. It
        holds the locks it would have taken (role, task, receiving role, links)
        until the timeout and then fails, the way an unanswered command would."""
        if not isfinite(stale_claim_timeout) or stale_claim_timeout < 0:
            raise ValueError("Stale-claim timeout must be finite and nonnegative")
        self.stale_claim_timeout = stale_claim_timeout
        """``mask_mode`` selects how each role's local action mask is built from
        the SAME delivered evidence:
          dependency  full CoHeal check, including the acting role's own
                      prerequisites (the original behaviour);
          liveness    infrastructure/action constraints are checked, but the
                      acting role's own prerequisites are ignored: it only has
                      to be alive (MATRA-adapted invalid-action masking);
          none        only local process facts (authorized, not busy); any
                      infeasible command is rejected by the simulator (plain QMIX).
        ``operational_feature`` ("dependency" or "liveness") sets how the
        observation's ``operational`` field is derived; by default it follows
        the mask mode (``none`` uses liveness)."""
        # ``resource_fields`` (Experiment D; default none = original observation): extra
        # observation fields, the SAME for every arm, giving each named infrastructure
        # resource's status as delivered (1 up, 0 down, UNKNOWN if its host is not heard).
        if not set(resource_fields) <= initial.network.resources.keys() or len(set(resource_fields)) != len(resource_fields):
            raise ValueError("Resource fields must name distinct known resources")
        self._resource_fields = tuple(resource_fields)
        if mask_mode not in ("dependency", "liveness", "none"):
            raise ValueError("Unknown mask mode")
        if operational_feature not in (None, "dependency", "liveness"):
            raise ValueError("Unknown operational feature mode")
        self.mask_mode = mask_mode
        self.operational_feature = operational_feature or (
            "dependency" if mask_mode == "dependency" else "liveness")
        if set(initial.instances) != set(ROLES) or set(catalog) != set(ROLES):
            raise ValueError("The environment requires exactly R1 and R2")
        if type(horizon) is not int or horizon < 1 or not services:
            raise ValueError("A positive integer horizon and mission services are required")
        if len({service.name for service in services}) != len(services):
            raise ValueError("Mission service names must be unique")
        for service in services:
            if (service.communication_task is not None and service.communication_task not in initial.services
                    or not set(service.required_resources) <= initial.network.resources.keys()):
                raise ValueError(f"Unknown prerequisite for service {service.name}")
        for row in catalog.values():
            if tuple(type(action) for action in row) != (ActivateRoute, AssignRelay, ReassignTask):
                raise ValueError("Each catalog must preserve the fixed action ordering")
        if any(not isinstance(item.action, Reconstruct) or item.start_communication_bytes
               for item in seed_attempts):
            raise ValueError("Seed attempts require reconstruction and completion-only communication")
        self._initial = initial
        self._catalog = dict(catalog)
        self._services = tuple(services)
        self._essential = tuple(essential_links)
        self._nodes = tuple(sorted(initial.network.nodes))
        self._links = tuple(sorted({(link.source, link.target) for link in initial.physical_links}))
        self._tasks = tuple(sorted(initial.services))
        self.observation_fields = (
            ("operational", "authorized", "busy", "ai_health")
            + tuple(f"link:{source}->{target}" for source, target in self._links)
            + tuple(f"task:{task}:{field}" for task in self._tasks for field in ("up", "assigned"))
            + tuple(f"node:{node}:{field}" for node in self._nodes
                    for field in ("energy", "report_age", "own_host"))
        )
        self.observation_fields += tuple(f"resource:{name}:up" for name in self._resource_fields)
        self._horizon = horizon
        self.resource_aware = resource_aware
        self.advertisements = advertisements
        self._policy_bootstrap = policy_bootstrap
        self.telemetry = telemetry
        if resource_aware:
            self.observation_fields += (
                tuple(f"quote:{index}:{field}" for index in range(1, len(ACTIONS)) for field in QUOTE_FIELDS)
                + tuple(f"peer_route:{field}" for field in QUOTE_FIELDS)
                + ("peer_route:available", "peer_route:valid", "peer_route:age")
            )
        self._faults = tuple(failures)
        self._seed_attempts = tuple(seed_attempts)
        self._ai_health = dict(ai_health or {})
        if any(value < 0 or value > 1 or not isfinite(value) for value in self._ai_health.values()):
            raise ValueError("Supplied AI-health scores must be in [0, 1]")
        self._durations = durations
        self._weights = weights
        self._action_profiles = dict(action_profiles or {})
        if any(not isfinite(seconds) or seconds <= 0 or type(size) is not int or size < 0
               for seconds, size in self._action_profiles.values()):
            raise ValueError("Action profiles require positive duration and nonnegative byte count")
        self.reset()

    def reset(self) -> dict[str, tuple[float, ...]]:
        reset_policy = getattr(self._policy_bootstrap, "reset", None)
        if reset_policy is not None:
            reset_policy()
        self._state = self._initial
        self._time = 0
        self._pending: list[Pending] = []
        self._stale: set[int] = set()
        self._fault_remaining = list(self._faults)
        self._seed_remaining = list(self._seed_attempts)
        self._events: list[dict[str, object]] = []
        self._trajectory: list[dict[str, object]] = []
        self._heard: dict[str, dict[str, float]] = {role: {} for role in ROLES}
        self._observer_instances: dict[str, str] = {}
        self._loss = 0.0
        self._packets: list[Advertisement] = []
        self._received: dict[str, Advertisement] = {}
        self._sequence = 0
        self._report_bus = MessageBus(self.telemetry) if self.telemetry is not None else None
        self._ack_bus = MessageBus(self.telemetry) if self.telemetry is not None else None
        self._ack_sequence = 0
        self._seen_acks: dict[str, int] = {role: 0 for role in ROLES}
        self._process_events()
        self._refresh()
        return self.get_observations()

    def get_observations(self) -> dict[str, tuple[float, ...]]:
        return dict(self._observations)

    def get_available_actions(self) -> dict[str, tuple[bool, ...]]:
        return dict(self._masks)

    def get_local_instance_id(self, role: str) -> str:
        """The local process identity used to reset that role's controller memory."""
        return self._state.instances[role].instance_id

    def get_local_acknowledgements(self, role: str) -> tuple[dict[str, object], ...]:
        """Return only newly delivered acknowledgements for this role's current process."""
        if role not in ROLES or self._ack_bus is None:
            raise ValueError("Delivered acknowledgements require a configured role and transport")
        host = self._state.instances[role].role.host
        records = [packet for (receiver, _, kind), packet in self._ack_bus.received.items()
                   if receiver == host and kind == "ack:" + role
                   and packet.message.sequence > self._seen_acks[role]
                   and packet.message.payload["instance"] == self._state.instances[role].instance_id
                   and self._time - packet.message.sent <= self.telemetry.max_age]
        records.sort(key=lambda item: item.message.sequence)
        if records:
            self._seen_acks[role] = records[-1].message.sequence
        return tuple({**packet.message.payload, "sent": packet.message.sent,
                      "received": packet.received} for packet in records)

    @property
    def reward_weights(self) -> RewardWeights:
        return self._weights

    def get_global_state(self, *, include_history: bool = True) -> dict[str, object]:
        """Centralized training and diagnostics interface."""
        state = {
            "snapshot": self._state, "time": self._time, "pending": tuple(self._pending),
            "remaining_failures": tuple(self._fault_remaining),
            "remaining_seed_attempts": tuple(self._seed_remaining),
            "ai_health": dict(self._ai_health), "last_reports": deepcopy(self._heard),
            "mission_loss": self._loss,
            "advertisements_pending": tuple(self._packets),
            "telemetry_sent_bytes": self._report_bus.sent_bytes if self._report_bus else 0,
            "telemetry_delivered_bytes": self._report_bus.delivered_bytes if self._report_bus else 0,
            "ack_sent_bytes": self._ack_bus.sent_bytes if self._ack_bus else 0,
            "ack_delivered_bytes": self._ack_bus.delivered_bytes if self._ack_bus else 0,
        }
        if include_history:
            state.update(trajectory=deepcopy(self._trajectory), events=deepcopy(self._events))
        return state

    def _refresh(self) -> None:
        observations = {}
        masks = {}
        if self._report_bus is not None:
            self._report_bus.advance(self._time, reachable=self._state.network.reachable)
            self._ack_bus.advance(self._time, reachable=self._state.network.reachable)
        for role in ROLES:
            view = (delivered_view(self._initial, role, self._report_bus, self._time,
                                  host_override=self._state.instances[role].role.host)
                    if self._report_bus is not None else local_view(self._state, role))
            instance = self._state.instances[role]
            host = instance.role.host
            heard = self._heard[role]
            if self._observer_instances.get(role) != instance.instance_id:
                heard.clear()
                self._observer_instances[role] = instance.instance_id
            for node in view.reporters:
                heard[node] = (self._report_bus.received[(host, node, "telemetry")].message.sent
                               if self._report_bus is not None else self._time)
            authorized = self._state.command_owners.get(role) == instance.instance_id
            busy = any(("role", role) in work.locks for work in self._pending)
            alive_view = _liveness_view(view, role)
            operational = (view.operational if self.operational_feature == "dependency"
                           else alive_view.operational)
            features = [operational, float(authorized), float(busy),
                        self._ai_health.get(instance.instance_id, UNKNOWN)]
            links = {(link.source, link.target) for link in view.projected.network.links
                     if link.delivery_ratio >= view.projected.network.minimum_delivery_ratio
                     and link.latency_ms <= view.projected.network.maximum_link_latency_ms}
            features.extend(float(pair in links) if set(pair) <= view.reporters else UNKNOWN
                            for pair in self._links)
            for task in self._tasks:
                known = task in view.task_status
                features.append(float(view.task_status[task]) if known else UNKNOWN)
                features.append(float(role in view.projected.services[task].task.responsible_role_ids)
                                if known else UNKNOWN)
            for node in self._nodes:
                energy = view.projected.budgets.get((node, "energy"))
                features.extend((
                    min(energy / 4, 1) if energy is not None else UNKNOWN,
                    min((self._time - heard[node]) / self._horizon, 1) if node in heard else UNKNOWN,
                    float(node == host),
                ))
            for name in self._resource_fields:
                resource = view.projected.network.resources.get(name)
                features.append(float(resource.operational) if resource is not None and resource.host in view.reporters
                                else UNKNOWN)
            if self.resource_aware:
                for action in self._catalog[role]:
                    features.extend(self._quote(action, view.projected))
                report = self._received.get(role)
                if (report is not None and report.receiver_instance == instance.instance_id
                        and self._time - report.sent < self.advertisements.expires):
                    features.extend((*report.quote, float(report.available), 1.0,
                                     (self._time - report.sent) / self.advertisements.expires))
                else:
                    features.extend((*UNKNOWN_QUOTE, UNKNOWN, 0.0, UNKNOWN))
            observations[role] = tuple(features)
            evidence = {"dependency": view, "liveness": alive_view}.get(self.mask_mode)
            masks[role] = (True,) + tuple(
                authorized and not busy and (evidence is None or available(evidence, role, action))
                for action in self._catalog[role]
            )
        self._observations = observations
        self._masks = masks
        if self._report_bus is not None:
            self._views = {role: delivered_view(self._initial, role, self._report_bus,
                self._time, host_override=self._state.instances[role].role.host) for role in ROLES}
            publish_local_reports(self._state, self._report_bus, self._time)

    def _quote(self, action: Command, evidence: SimulationState) -> tuple[float, ...]:
        duration, size = self._action_profiles.get(action.action_id, (self._durations.for_action(action), 32))
        payer = (action.provider if isinstance(action, AssignRelay)
                 else action.energy_host if isinstance(action, ActivateRoute) else None)
        budget = evidence.budgets.get((payer, "energy")) if payer is not None else None
        return (min(getattr(action, "energy_cost", 0) / 4, 1), min(duration / 8, 1),
                min(size / 128, 1), min(budget / 4, 1) if budget is not None else UNKNOWN,
                float(budget is not None))

    def _send_advertisements(self) -> None:
        settings = self.advertisements
        if settings is None:
            return
        for sender, receiver in (ROLES, ROLES[::-1]):
            source, target = self._state.instances[sender], self._state.instances[receiver]
            if (not self._state.network.reachable(source.role.host, target.role.host)
                    or not source.role.enabled
                    or self._state.command_owners.get(sender) != source.instance_id):
                continue
            self._sequence += 1
            self._packets.append(Advertisement(
                sender, receiver, source.instance_id, target.instance_id, self._time,
                self._time + settings.delay,
                self._quote(self._catalog[sender][0],
                            self._views[sender].projected if self._report_bus is not None
                            else local_view(self._state, sender).projected),
                self._masks[sender][1], self._sequence,
            ))
            self._log("advertisement_sent", sender, receiver=receiver, bytes=settings.size)

    def _deliver_advertisements(self) -> None:
        for packet in tuple(self._packets):
            if packet.due != self._time:
                continue
            self._packets.remove(packet)
            source, target = self._state.instances[packet.sender], self._state.instances[packet.receiver]
            every = self.advertisements.drop_every
            if ((every and packet.sequence % every == 0)
                    or (source.instance_id, target.instance_id) != (packet.sender_instance, packet.receiver_instance)
                    or not self._state.network.reachable(source.role.host, target.role.host)):
                self._log("advertisement_dropped", packet.sender, receiver=packet.receiver)
                continue
            self._received[packet.receiver] = packet
            self._log("advertisement_received", packet.sender, receiver=packet.receiver, sent=packet.sent)

    def _mission(self) -> dict[str, bool]:
        return {service.name: service.available(self._state) for service in self._services}

    def _availability(self, status: dict[str, bool]) -> float:
        return fsum(service.weight for service in self._services if status[service.name]) / fsum(
            service.weight for service in self._services
        )

    def _link_fraction(self) -> float:
        network = self._state.network
        working = {(link.source, link.target) for link in network.links
                   if network.is_operational(link.source) and network.is_operational(link.target)
                   and link.delivery_ratio >= network.minimum_delivery_ratio
                   and link.latency_ms <= network.maximum_link_latency_ms}
        return (sum(pair in working for pair in self._essential) / len(self._essential)
                if self._essential else 0.0)

    def _log(self, kind: str, action_id: str, **details: object) -> None:
        self._events.append({"time": self._time, "kind": kind, "action": action_id, **details})

    def _queue_ack(self, action: Command | Reconstruct, kind: str,
                   *, energy: int = 0, size: int = 0) -> None:
        if self._ack_bus is None or isinstance(action, Reconstruct):
            return
        actor = self._state.instances[action.actor.role_id]
        target = actor.role.host
        if isinstance(action, AssignRelay):
            source = action.provider
        elif isinstance(action, ActivateRoute):
            source = action.controller
        else:
            source = target
        self._ack_sequence += 1
        self._ack_bus.send(Message(source, target, "ack:" + action.actor.role_id,
            {"kind": kind, "action": action.action_id, "instance": actor.instance_id,
             "energy": energy, "bytes": size}, self._time, self._ack_sequence, 16),
            link_available=self._state.network.reachable(source, target))

    def _start(self, action: Command | Reconstruct, communication: int) -> None:
        role = action.role_id if isinstance(action, Reconstruct) else action.actor.role_id
        locks: set[tuple[str, object]] = {("role", role)}
        if isinstance(action, (AssignRelay, ReassignTask)):
            locks.add(("task", action.task_id))
        if isinstance(action, ReassignTask):
            locks.add(("role", action.new_role_id))
        if isinstance(action, (AssignRelay, ActivateRoute)):
            locks.update(("link", (link.source, link.target)) for link in action.links)
        if any(locks & work.locks for work in self._pending):
            self._log("rejected", action.action_id, reason="conflict")
            self._queue_ack(action, "rejected")
            return
        check = apply_action(self._state, action)
        if isinstance(action, Reconstruct) and self._policy_bootstrap is not None:
            seed = self._state.seeds.get(action.seed_id)
            incumbent = self._state.instances.get(action.role_id)
            prerequisites = {}
            if seed is not None and incumbent is not None:
                bootstrap = evaluate_reconstruction(
                    self._state.network, seed, action.host, incumbent.role, (),
                    self._state.bootstrap_permits,
                )
                prerequisites = {field: getattr(bootstrap, field) for field in (
                    "seed_ready", "seed_operational", "replacement_host_available",
                    "bootstrap_route", "software_and_state", "authority_valid",
                )}
            self._log("bootstrap_preflight", action.action_id, seed=action.seed_id, host=action.host,
                      role=action.role_id, feasible=check.success,
                      authorized=self._state.bootstrap_permits.permits(action.role_id, action.host),
                      prerequisites=prerequisites,
                      blockers=[asdict(item) for item in check.event.blockers])
        if not check.success:
            actor = (None if isinstance(action, Reconstruct)
                     else self._state.instances.get(action.actor.role_id))
            if (self.stale_claim_timeout > 0 and actor is not None
                    and not operationally_available(actor.role, self._state.network)):
                stale = Pending(self._time + self.stale_claim_timeout, action, frozenset(locks), 0)
                self._pending.append(stale)
                self._stale.add(id(stale))
                self._log("stale_claim", action.action_id, due=stale.due,
                          blockers=[asdict(item) for item in check.event.blockers])
                return
            self._log("rejected", action.action_id, blockers=[asdict(item) for item in check.event.blockers])
            self._queue_ack(action, "rejected")
            return
        duration, communication = self._action_profiles.get(
            action.action_id, (self._durations.for_action(action), communication),
        )
        due = self._time + duration
        if not isfinite(due) or due <= self._time:
            raise ValueError("Completion must be finite and follow action start")
        self._pending.append(Pending(due, action, frozenset(locks), communication))
        self._log("started", action.action_id, due=due, duration=duration)

    def _process_events(self) -> None:
        for fault in tuple(self._fault_remaining):
            if fault.time == self._time:
                self._state = apply_failure(self._state, fault.fault)
                self._fault_remaining.remove(fault)
                self._log("failure", fault.fault.scenario_id,
                          mission_availability=self._availability(self._mission()))
        for work in tuple(self._pending):
            if work.due != self._time:
                continue
            self._pending.remove(work)
            action = work.action
            if id(work) in self._stale:
                self._stale.discard(id(work))
                self._log("rejected", action.action_id, phase="timeout")
                self._queue_ack(action, "rejected")
                continue
            before = self._mission()
            result = apply_action(self._state, action)
            if not result.success:
                self._log("rejected", action.action_id, phase="completion",
                          blockers=[asdict(item) for item in result.event.blockers])
                self._queue_ack(action, "rejected")
                continue
            communication = work.communication_bytes
            if isinstance(action, Reconstruct) and self._policy_bootstrap is not None:
                receipt = self._policy_bootstrap(action, result.state, self._time)
                self._log("policy_bootstrap", action.action_id, **receipt)
                if not receipt["loaded"]:
                    self._log("rejected", action.action_id, phase="completion", reason=receipt["reason"])
                    continue
                communication = receipt["network_bytes"]
            energy = sum(amount - result.state.budgets[key] for key, amount in self._state.budgets.items()
                         if key[1] == "energy")
            self._state = result.state
            self._queue_ack(action, "completed", energy=energy, size=communication)
            restored = [name for name, up in self._mission().items() if up and not before[name]]
            self._log("reconstructed" if isinstance(action, Reconstruct) else "completed",
                      action.action_id, energy=energy, bytes=communication, restored=restored,
                      mission_availability=self._availability(self._mission()))
        for attempt in tuple(self._seed_remaining):
            if attempt.time == self._time:
                self._seed_remaining.remove(attempt)
                instance = self._state.instances[attempt.action.role_id]
                if (operationally_available(instance.role, self._state.network)
                        and self._state.command_owners.get(instance.role.role_id) == instance.instance_id):
                    self._log("seed_skipped", attempt.action.action_id, reason="incumbent operational")
                else:
                    self._start(attempt.action, attempt.communication_bytes)
        self._deliver_advertisements()

    def step(
        self, actions: dict[str, int],
    ) -> tuple[dict[str, tuple[float, ...]], float, bool, dict[str, tuple[bool, ...]]]:
        """Submit both actions. Shared reward is a centralized training signal."""
        if self._time >= self._horizon:
            raise RuntimeError("Episode ended; call reset()")
        if set(actions) != set(ROLES) or any(type(index) is not int or not 0 <= index < len(ACTIONS)
                                              for index in actions.values()):
            raise ValueError("Submit one valid action index for each role")
        before_mission = self._availability(self._mission())
        before_links = self._link_fraction()
        before_loss = self._loss
        start = len(self._events)
        decisions = self.get_observations()
        masks = self.get_available_actions()
        self._send_advertisements()
        for role in ROLES:
            index = actions[role]
            if not masks[role][index]:
                self._log("rejected", role, reason="masked", index=index)
            elif index:
                self._start(bind(self._catalog[role][index - 1], self._state, role), 32)
        end = self._time + 1
        while self._time < end:
            next_time = min([end]
                            + [event.time for event in self._fault_remaining if event.time > self._time]
                            + [event.time for event in self._seed_remaining if event.time > self._time]
                            + [packet.due for packet in self._packets]
                            + [work.due for work in self._pending])
            self._loss += (next_time - self._time) * (1 - self._availability(self._mission()))
            self._time = next_time
            self._process_events()
        done = self._time == self._horizon
        if done:
            for work in self._pending:
                self._log("unfinished", work.action.action_id)
        events = self._events[start:]
        restored = {name for event in events for name in event.get("restored", ())}
        components = {
            "mission": self._availability(self._mission()) - before_mission,
            "links": self._link_fraction() - before_links,
            "restoration": len(restored) / len(self._services),
            "energy": -sum(event.get("energy", 0) for event in events) / 2,
            "communication": -sum(event.get("bytes", 0) for event in events) / 128,
            "rejection": -sum(event["kind"] == "rejected" for event in events) / 2,
        }
        outage_seconds = self._loss - before_loss
        # Keep the original component schema for callers using the ablation.
        if self._weights.outage:
            components["outage"] = -outage_seconds
        reward = fsum(getattr(self._weights, key) * value for key, value in components.items())
        self._refresh()
        self._trajectory.append({
            "time": self._time, "actions": dict(actions), "observations": decisions, "masks": masks,
            "next_observations": self.get_observations(), "next_masks": self.get_available_actions(),
            "reward": reward, "reward_components": components, "mission_services": self._mission(),
            "mission_availability": self._availability(self._mission()), "mission_loss": self._loss,
            "outage_seconds": outage_seconds,
            "events": events, "terminated": done,
        })
        return self.get_observations(), reward, done, self.get_available_actions()
