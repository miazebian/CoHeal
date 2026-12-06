"""Deterministic mission timeline in seconds, independent of recovery search."""

from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from math import fsum, isfinite
from typing import Callable

from coheal.simulation.actions import (
    ActivateRoute, ActivateStandby, Actor, AssignRelay, Blocker, ReassignTask, Reconstruct,
    SimulationAction, apply_action,
)
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.state import SimulationState
from coheal.core.dependencies import operationally_available


def _nonnegative(value: float) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError("Times, weights and costs must be finite and nonnegative")


@dataclass(frozen=True)
class MissionService:
    name: str
    communication_task: str | None = None
    required_resources: tuple[str, ...] = ()
    weight: float = 1

    def __post_init__(self) -> None:
        _nonnegative(self.weight)
        if not self.weight or not (self.communication_task or self.required_resources):
            raise ValueError("A service needs a positive weight and at least one prerequisite")

    def available(self, state: SimulationState) -> bool:
        return (self.communication_task is None or state.service_up(self.communication_task)) and all(
            state.network.resources[name].operational
            and state.network.is_operational(state.network.resources[name].host)
            for name in self.required_resources
        )


@dataclass(frozen=True)
class Durations:
    bootstrap: float = 3
    route_activation: float = 1
    relay_reassignment: float = 2
    task_reassignment: float = 1
    service_configuration: float = 1
    noop: float = 1
    standby_failover: float = 1

    def __post_init__(self) -> None:
        for value in vars(self).values():
            _nonnegative(value)
        if min(self.bootstrap, self.route_activation, self.relay_reassignment,
               self.task_reassignment, self.noop, self.standby_failover) <= 0:
            raise ValueError("Actions need positive durations")

    def for_action(self, action: SimulationAction) -> float:
        if isinstance(action, Reconstruct):
            return self.bootstrap
        if isinstance(action, ActivateStandby):
            return self.bootstrap if action.cold else self.standby_failover
        if isinstance(action, AssignRelay):
            return self.relay_reassignment + self.service_configuration
        if isinstance(action, ActivateRoute):
            return self.route_activation
        if isinstance(action, ReassignTask):
            return self.task_reassignment
        return self.noop


@dataclass(frozen=True)
class StandbyCost:
    software_bytes: int = 0
    state_bytes: int = 0
    energy: float = 0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in (self.software_bytes, self.state_bytes)):
            raise ValueError("Storage sizes must be nonnegative integer byte counts")
        _nonnegative(self.energy)


@dataclass(frozen=True)
class TimedCommand:
    time: float
    action: SimulationAction
    communication_bytes: int = 0
    start_communication_bytes: int = 0

    def __post_init__(self) -> None:
        _nonnegative(self.time)
        if any(type(value) is not int or value < 0
               for value in (self.communication_bytes, self.start_communication_bytes)):
            raise ValueError("Communication overhead must be a nonnegative integer byte count")


@dataclass(frozen=True)
class ActivationStages:
    """Synthetic stage times applied equally to a Seed and a flexible cold vault."""

    source_host: str
    target_host: str
    artifact_bytes: int
    bandwidth_bytes_per_second: float
    preparation: float = .2
    verification: float = .2
    installation: float = .4
    authorization: float = .2
    first_decision: float = .5

    def __post_init__(self) -> None:
        if type(self.artifact_bytes) is not int or self.artifact_bytes < 0:
            raise ValueError("Artifact size must be nonnegative bytes")
        if not isfinite(self.bandwidth_bytes_per_second) or self.bandwidth_bytes_per_second <= 0:
            raise ValueError("Bandwidth must be positive")
        for value in (self.preparation, self.verification, self.installation,
                      self.authorization, self.first_decision):
            _nonnegative(value)

    @property
    def transfer(self) -> float:
        return (self.artifact_bytes / self.bandwidth_bytes_per_second
                if self.source_host != self.target_host else 0.0)

    @property
    def completion(self) -> float:
        return self.preparation + self.transfer + self.verification + self.installation + self.authorization

    @property
    def first_action_time(self) -> float:
        return self.completion + self.first_decision


@dataclass(frozen=True)
class TimedFailure:
    time: float
    fault: FailureScenario

    def __post_init__(self) -> None:
        _nonnegative(self.time)


@dataclass(frozen=True)
class AvailabilitySample:
    time: float
    services: dict[str, bool]
    mission_availability: float
    actionable_roles: tuple[str, ...]
    operational_roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class TimelineEvent:
    time: float
    kind: str
    subject: str
    outcome: str
    blockers: tuple[Blocker, ...] = ()
    service_changes: dict[str, bool] = field(default_factory=dict)
    completion_time: float | None = None


@dataclass(frozen=True)
class RuntimeCost:
    bootstrap_energy: int = 0
    execution_energy: int = 0
    communication_bytes: int = 0
    failover_energy: int = 0


@dataclass(frozen=True)
class TimelineResult:
    failure_time: float
    horizon: float
    cumulative_mission_loss: float
    time_to_actionable_role: float | None
    time_to_service: dict[str, float | None]
    time_to_full_mission: float | None
    services_available_at_horizon: dict[str, bool]
    services_available_at_failure: dict[str, bool]
    unresolved_services: tuple[str, ...]
    standby: StandbyCost
    runtime: RuntimeCost
    final_budgets: tuple[tuple[str, str, int], ...]
    samples: tuple[AvailabilitySample, ...]
    events: tuple[TimelineEvent, ...]


def run_timeline(
    initial: SimulationState,
    services: tuple[MissionService, ...],
    commands: tuple[TimedCommand, ...],
    failures: tuple[TimedFailure, ...],
    *,
    failure_time: float,
    horizon: float,
    critical_actions: tuple[AssignRelay, ...] = (),
    durations: Durations = Durations(),
    standby: StandbyCost = StandbyCost(),
    lock_shared_resources: bool = False,
    skip_redundant_activation: bool = False,
    activation_stages: dict[str, ActivationStages] | None = None,
    on_activation_complete: Callable[[SimulationState, float, SimulationAction], None] | None = None,
    on_first_decision: Callable[[SimulationState, float, SimulationAction], tuple[TimedCommand, ...]] | None = None,
    decision_retry: float | None = None,
) -> TimelineResult:
    """Execute an explicit script. At equal times, fail, complete, start, then stop.

    ``decision_retry`` (s; default None = decide once, the original behaviour): if the
    first-decision callback returns no command, call it again this many seconds later,
    until it returns a command or the horizon ends (Step 3b Deviation 5)."""
    if decision_retry is not None and (not isfinite(decision_retry) or decision_retry <= 0):
        raise ValueError("Decision retry interval must be positive and finite")
    _nonnegative(failure_time)
    _nonnegative(horizon)
    end = failure_time + horizon
    _nonnegative(end)
    if not services or len({service.name for service in services}) != len(services):
        raise ValueError("Provide a nonempty mission with unique service names")
    for service in services:
        if (service.communication_task is not None and service.communication_task not in initial.services
                or not set(service.required_resources) <= initial.network.resources.keys()):
            raise ValueError(f"Unknown prerequisite for service {service.name}")

    def status(state: SimulationState) -> dict[str, bool]:
        return {service.name: service.available(state) for service in services}

    def sample(time: float, state: SimulationState) -> AvailabilitySample:
        availability = status(state)
        roles = set()
        for action in critical_actions:
            role_id = action.actor.role_id
            instance = state.instances.get(role_id)
            if instance is not None and apply_action(
                state, replace(action, actor=Actor(role_id, instance.instance_id)),
            ).success:
                roles.add(role_id)
        return AvailabilitySample(time, availability, fsum(
            service.weight for service in services if availability[service.name]
        ) / total_weight, tuple(sorted(roles)), tuple(
            role_id for role_id, instance in sorted(state.instances.items())
            if operationally_available(instance.role, state.network)
        ))

    total_weight = fsum(service.weight for service in services)
    queue = []
    for index, failure in enumerate(failures):
        if failure.time <= end:
            heappush(queue, (failure.time, 0, index, failure))
    for index, command in enumerate(commands):
        if command.time <= end:
            heappush(queue, (command.time, 2, index, command))
    heappush(queue, (failure_time, 3, 0, None))
    heappush(queue, (end, 4, 0, None))

    state = initial
    samples = []
    events = []
    running: dict[int, tuple[set[str], TimedCommand]] = {}
    reserved: set[str] = set()
    runtime = RuntimeCost()
    stages = activation_stages or {}
    next_index = len(commands)
    def partial_transfer(command: TimedCommand, now: float) -> int:
        plan = stages.get(command.action.action_id)
        if plan is None or plan.transfer == 0:
            return 0
        elapsed = now - command.time - plan.preparation
        if 0 < elapsed < plan.transfer:
            return min(plan.artifact_bytes, int(plan.bandwidth_bytes_per_second * elapsed))
        return 0
    sample_time = 0.0
    while queue:
        time, phase, index, item = heappop(queue)
        if time != sample_time:
            samples.append(sample(sample_time, state))
            sample_time = time
        if phase == 0:
            before = status(state)
            state = apply_failure(state, item.fault)
            changes = {key: value for key, value in status(state).items() if value != before[key]}
            events.append(TimelineEvent(time, "failure", item.fault.scenario_id, "applied",
                                        service_changes=changes))
            for active, (roles, command) in tuple(running.items()):
                check = apply_action(state, command.action)
                if not check.success:
                    del running[active]
                    reserved.difference_update(roles)
                    sent = partial_transfer(command, time)
                    if sent:
                        runtime = replace(runtime, communication_bytes=runtime.communication_bytes + sent)
                        events.append(TimelineEvent(time, "transfer_incomplete", command.action.action_id,
                                                    f"{sent} of {stages[command.action.action_id].artifact_bytes} bytes"))
                    events.append(TimelineEvent(time, "action_interrupted", command.action.action_id,
                                                check.event.reason, check.event.blockers))
        elif phase == 2:
            action = item.action
            if skip_redundant_activation and isinstance(action, (Reconstruct, ActivateStandby)):
                incumbent = state.instances[action.role_id]
                if (operationally_available(incumbent.role, state.network)
                        and state.command_owners.get(action.role_id) == incumbent.instance_id):
                    events.append(TimelineEvent(time, "activation_skipped", action.action_id,
                                                "incumbent operational and authorized"))
                    continue
            if isinstance(action, (Reconstruct, ActivateStandby)):
                roles = {action.role_id}
            elif isinstance(action, ReassignTask):
                roles = {action.actor.role_id, action.new_role_id}
            elif isinstance(action, (AssignRelay, ActivateRoute)):
                roles = {action.actor.role_id}
            else:
                roles = set()
            if lock_shared_resources and isinstance(action, (AssignRelay, ReassignTask)):
                roles.add("task:" + action.task_id)
            if lock_shared_resources and isinstance(action, AssignRelay):
                roles.add("provider:" + action.provider)
            blockers = tuple(Blocker("role_busy", role) for role in sorted(roles & reserved))
            if not blockers:
                blockers = apply_action(state, action).event.blockers
            if blockers:
                events.append(TimelineEvent(time, "action_start_rejected", action.action_id,
                                            "preconditions not met", blockers))
                continue
            plan = stages.get(action.action_id)
            finish = time + (plan.completion if plan is not None else durations.for_action(action))
            if not isfinite(finish) or finish <= time:
                raise ValueError("Completion must be finite and follow action start")
            running[index] = (roles, item)
            reserved.update(roles)
            runtime = replace(runtime, communication_bytes=(
                runtime.communication_bytes + item.start_communication_bytes
            ))
            heappush(queue, (finish, 1, index, item))
            if plan is not None:
                cursor = time
                for stage, duration in (("preparation", plan.preparation),
                                        ("transfer", plan.transfer),
                                        ("verification", plan.verification),
                                        ("installation", plan.installation),
                                        ("authorization", plan.authorization)):
                    cursor += duration
                    heappush(queue, (cursor, .5, index, (stage, item)))
                if finish + plan.first_decision <= end:
                    heappush(queue, (finish + plan.first_decision, 3, index,
                                     ("first_decision", action)))
            events.append(TimelineEvent(time, "action_start", action.action_id, "preconditions passed",
                                        completion_time=finish))
        elif phase == .5 and index in running:
            stage, command = item
            plan = stages[command.action.action_id]
            if stage == "transfer" and plan.transfer:
                if not state.network.reachable(plan.source_host, plan.target_host):
                    roles, _ = running.pop(index)
                    reserved.difference_update(roles)
                    events.append(TimelineEvent(time, "action_interrupted", command.action.action_id,
                                                "artifact transfer failed",
                                                (Blocker("transfer_route_unavailable", plan.target_host),)))
                    continue
                runtime = replace(runtime, communication_bytes=runtime.communication_bytes + plan.artifact_bytes)
            events.append(TimelineEvent(time, "activation_stage", command.action.action_id, stage))
        elif phase == 1 and index in running:
            roles, command = running.pop(index)
            reserved.difference_update(roles)
            action = command.action
            before = status(state)
            result = apply_action(state, action)
            if result.success:
                spent = sum(amount - result.state.budgets[key] for key, amount in state.budgets.items()
                            if key[1] == "energy")
                runtime = RuntimeCost(
                    runtime.bootstrap_energy + (spent if isinstance(action, Reconstruct) else 0),
                    runtime.execution_energy + (0 if isinstance(action, (Reconstruct, ActivateStandby)) else spent),
                    runtime.communication_bytes + command.communication_bytes,
                    runtime.failover_energy + (spent if isinstance(action, ActivateStandby) else 0),
                )
                state = result.state
                if isinstance(action, (Reconstruct, ActivateStandby)) and on_activation_complete is not None:
                    on_activation_complete(state, time, action)
            changes = {key: value for key, value in status(state).items() if value != before[key]}
            kind = "reconstruction" if result.success and isinstance(action, Reconstruct) else "action_completion"
            if result.success and isinstance(action, ActivateStandby):
                kind = "standby_failover"
            events.append(TimelineEvent(time, kind, action.action_id, result.event.reason,
                                        result.event.blockers, changes))
            for service, available in changes.items():
                if available:
                    events.append(TimelineEvent(time, "service_restored", service, "available"))
        elif phase == 3 and item is not None:
            kind, activation = item
            action_id = activation.action_id
            if any(event.subject == action_id and event.kind in ("reconstruction", "standby_failover")
                   for event in events):
                events.append(TimelineEvent(time, kind, action_id,
                                            "controller may decide from delivered observations"))
                if on_first_decision is not None:
                    commands = tuple(on_first_decision(state, time, activation))
                    for command in commands:
                        if command.time < time:
                            raise ValueError("Decision callback cannot schedule commands in the past")
                        if command.time <= end:
                            heappush(queue, (command.time, 2, next_index, command))
                            next_index += 1
                    if not commands and decision_retry is not None and time + decision_retry <= end:
                        heappush(queue, (time + decision_retry, 3, index, ("decision_retry", activation)))
        elif phase == 4:
            for _, command in running.values():
                sent = partial_transfer(command, time)
                if sent:
                    runtime = replace(runtime, communication_bytes=runtime.communication_bytes + sent)
                    events.append(TimelineEvent(time, "transfer_incomplete", command.action.action_id,
                                                f"{sent} of {stages[command.action.action_id].artifact_bytes} bytes"))
                events.append(TimelineEvent(time, "action_unfinished", command.action.action_id,
                                            "evaluation horizon reached"))
            events.append(TimelineEvent(time, "mission_termination", "mission", "horizon reached"))
            break
    samples.append(sample(end, state))
    window = [point for point in samples if point.time >= failure_time]
    loss = fsum((right.time - left.time) * (1 - left.mission_availability)
                for left, right in zip(window, window[1:]))
    service_times = {
        service.name: next((point.time - failure_time for point in window
                            if point.services[service.name]), None)
        for service in services
    }
    actionable = next((point.time - failure_time for point in window if point.actionable_roles), None)
    full = next((point.time - failure_time for point in window if all(point.services.values())), None)
    final_status = window[-1].services
    return TimelineResult(
        failure_time, horizon, loss, actionable, service_times, full, final_status,
        window[0].services, tuple(name for name, up in final_status.items() if not up),
        standby, runtime, tuple((uav, resource, amount)
                               for (uav, resource), amount in sorted(state.budgets.items())),
        tuple(samples), tuple(events),
    )
