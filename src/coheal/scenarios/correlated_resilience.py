"""Phase 11A synthetic generated-system comparison.

All oracle state inspection in this module is confined to generation, failure
injection, placement scoring, and offline diagnostics. Decision rules consume
only delayed host reports and their own preconfigured action catalogs.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import combinations
from math import fsum, sqrt
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter, process_time
import json

from coheal.core.dependencies import (EntityKind, EntityRef, RecoveryRole,
    RecoverySeed, RequiredFunction, operationally_available)
from coheal.core.feasibility import RecoveryAction, RecoveryTask
from coheal.core.network import InfrastructureResource, Link, NetworkSnapshot, UAV
from coheal.learning.observation import available
from coheal.reconstruction.authority import AuthorityPermits
from coheal.simulation.actions import (ActivateStandby, Actor, AssignRelay,
    ReassignTask, Reconstruct, apply_action)
from coheal.simulation.delivered_observation import delivered_view, publish_local_reports
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.failover import actionable_activation
from coheal.simulation.mar import mar_script
from coheal.simulation.messages import MessageBus, MessageSettings
from coheal.simulation.state import ActiveInstance, CriticalService, SimulationState
from coheal.simulation.timeline import (ActivationStages, Durations, MissionService,
    StandbyCost, TimedCommand, TimedFailure, run_timeline)
from coheal.simulation.search import search_recovery


SIZES = (12, 24, 48)
CORRELATIONS = (0.0, 0.5, 1.0)
ARMS = ("BLIND_TWO", "SIMPLE_FAILOVER", "COHEAL_TWO", "EXTRA_COST_AWARE",
        "MAR_OPTIMIZED", "COLD_OPTIMIZED", "COHEAL_SAME_MAR",
        "COHEAL_SEED", "COHEAL_COLD")
POLICY_BYTES = 4096  # Synthetic deterministic-controller image, not measured QMIX.
MESSAGE = MessageSettings(delay=0.5, max_age=2)
FAILURE_TIME = 2.0
HORIZON = 10.0


@dataclass(frozen=True)
class GeneratorSpec:
    sizes: tuple[int, ...] = SIZES
    development_per_cell: int = 1
    validation_per_cell: int = 1
    held_out_per_cell: int = 2
    chord_probability: float = 0.12
    marginal_failure_probability: float = 0.18
    correlations: tuple[float, ...] = CORRELATIONS
    faults_per_level: int = 3
    placement_credits: int = 4
    storage_bytes: int = POLICY_BYTES
    cpu_cap: float = 0.25
    energy_cap: float = 2.5
    base_seed: int = 11071

    def __post_init__(self):
        if (not self.sizes or any(size < 12 for size in self.sizes)
                or min(self.development_per_cell, self.validation_per_cell,
                       self.held_out_per_cell, self.faults_per_level) < 1
                or not 0 <= self.chord_probability <= 1
                or not 0 <= self.marginal_failure_probability <= 1
                or any(not 0 <= value <= 1 for value in self.correlations)
                or min(self.placement_credits, self.storage_bytes) < 0
                or self.cpu_cap < 0 or self.energy_cap < 0):
            raise ValueError("Invalid generated-system experiment specification")


@dataclass(frozen=True)
class GeneratedSystem:
    system_id: str
    split: str
    size: int
    family: str
    state: SimulationState
    actions: tuple[AssignRelay, ...]
    mission: tuple[MissionService, ...]
    candidates: tuple[str, ...]
    shared_domains: tuple[tuple[str, ...], ...]
    seed_hosts: tuple[str, ...]
    graph_digest: str


def _id_seed(spec: GeneratorSpec, split: str, size: int, family: str, index: int) -> int:
    key = f"{spec.base_seed}:{split}:{size}:{family}:{index}".encode()
    return int.from_bytes(sha256(key).digest()[:8], "big")


def manifest(spec: GeneratorSpec) -> dict[str, list[dict]]:
    """Freeze disjoint system identities before any arm or fault is evaluated."""
    output = {}
    for split, count in (("development", spec.development_per_cell),
                         ("validation", spec.validation_per_cell),
                         ("held_out", spec.held_out_per_cell)):
        output[split] = [{"system_id": f"{split}-{size}-{family}-{index}",
                          "size": size, "family": family, "index": index,
                          "generator_seed": _id_seed(spec, split, size, family, index)}
            for size in spec.sizes for family in ("diverse", "shared_risk")
            for index in range(count)]
    identities = [row["system_id"] for rows in output.values() for row in rows]
    if len(identities) != len(set(identities)):
        raise AssertionError("Split system identities overlap")
    return output


def generate_system(entry: dict, spec: GeneratorSpec) -> GeneratedSystem:
    """Generate a directed, baseline-feasible mission and typed recovery plane."""
    n, family = entry["size"], entry["family"]
    rng = Random(entry["generator_seed"])
    names = tuple(f"U{index:02d}" for index in range(n))
    nodes = {name: UAV(name) for name in names}
    arcs = {(names[i], names[(i + 1) % n]) for i in range(n)} | {
        (names[(i + 1) % n], names[i]) for i in range(n)}
    for i, source in enumerate(names):
        for j, target in enumerate(names):
            if abs(i-j) > 1 and source != target and rng.random() < spec.chord_probability:
                arcs.add((source, target))
    links = tuple(Link(*pair) for pair in sorted(arcs))
    hosts = (names[1], names[2])
    hub = names[3]
    candidate_hosts = tuple(names[i] for i in (5, 6, 7, 8))
    resources = {"mission_state": InfrastructureResource("mission_state", names[0])}
    for host in (*hosts, *candidate_hosts):
        for kind in ("compute", "power"):
            key = f"{kind}:{host}"
            resources[key] = InfrastructureResource(key, host)
        resources[f"vault:{host}"] = InfrastructureResource(f"vault:{host}", host)
    network = NetworkSnapshot(nodes, links, resources=resources)
    def role(role_id, host, shared):
        choices = ((hub,) if role_id == "R1" else (hub, names[10])) if shared else (
            hub, names[9 if role_id == "R1" else 10])
        return RecoveryRole(role_id, host, required_functions=(
            RequiredFunction("command_channel", tuple(EntityRef(EntityKind.UAV, item)
                                                     for item in choices)),
            RequiredFunction("compute", (EntityRef(EntityKind.INFRASTRUCTURE, f"compute:{host}"),)),
            RequiredFunction("energy", (EntityRef(EntityKind.INFRASTRUCTURE, f"power:{host}"),)),
        ))
    instances = {key: ActiveInstance(role(key, host, family == "shared_risk"), key + "-original")
                 for key, host in zip(("R1", "R2"), hosts)}
    provider_count = max(2, n // 12)
    providers = ((hub,) + tuple(names[n - i] for i in range(2, provider_count + 1))
                 if family == "shared_risk" else
                 tuple(names[n - 1 - i] for i in range(provider_count)))
    alternatives = tuple(names[9 - i] for i in range(max(2, n // 12)))
    capabilities = {name: frozenset({"relay"}) for name in set(providers + alternatives + hosts + candidate_hosts)}
    budgets = {(name, "energy"): 2 + rng.randrange(2) for name in capabilities}
    budgets.update({(host, "energy"): 2 for host in candidate_hosts})
    services, actions, mission = {}, [], []
    for index, provider in enumerate(providers):
        task_id = f"restore_{index}"
        candidates = tuple(RecoveryAction(f"{task_id}:{name}", task_id, name,
                        required_capabilities=("relay",), prerequisites=("state_ready",))
                           for name in (provider, alternatives[index]))
        assigned = frozenset({"R1" if index % 2 == 0 else "R2"})
        task = RecoveryTask(task_id, EntityRef(EntityKind.UAV, provider), candidates, assigned)
        services[task_id] = CriticalService(task, names[0], names[n-1], provider)
        mission.append(MissionService(task_id, task_id, weight=2 if index == 0 else 1))
        for role_id in instances:
            for candidate in candidates:
                actions.append(AssignRelay(f"{role_id}:{candidate.action_id}",
                    Actor(role_id, instances[role_id].instance_id), task_id,
                    candidate.action_id, candidate.command_target))
    prerequisites = {(task_id, "state_ready"): True for task_id in services}
    state = SimulationState(network, frozenset(links), frozenset(), instances, {}, services,
        {role_id: instance.instance_id for role_id, instance in instances.items()},
        AuthorityPermits(frozenset(("R1", host) for host in candidate_hosts)),
        capabilities, budgets, prerequisites)
    if not all(state.service_up(task) for task in services):
        raise AssertionError("Generated baseline mission is unavailable")
    if not all(any(apply_action(state, action).success for action in actions
                   if action.task_id == task_id and action.provider != service.provider)
               for task_id, service in services.items()):
        raise AssertionError("Generated task has no feasible alternative provider")
    if not all(network.reachable(link.source, link.target)
               for link in links[:min(8, len(links))]):
        raise AssertionError("Generated directed links are unusable")
    graph_key = json.dumps({"nodes": names, "links": sorted(arcs),
        "roles": [(key, value.role.host, [asdict(x) for x in value.role.required_functions])
                  for key, value in sorted(instances.items())],
        "tasks": [(name, service.provider) for name, service in sorted(services.items())]}, sort_keys=True)
    digest = sha256(graph_key.encode()).hexdigest()
    domain = (hosts[0], hosts[1], hub, providers[0]) if family == "shared_risk" else (
        hosts[0], providers[0])
    return GeneratedSystem(entry["system_id"], entry["system_id"].split("-")[0], n, family,
        state, tuple(actions), tuple(mission), candidate_hosts, (domain,), candidate_hosts,
        digest)


def sample_fault(system: GeneratedSystem, spec: GeneratorSpec, correlation: float,
                 index: int) -> tuple[FailureScenario, dict]:
    """Mixture of common and individual Bernoulli draws with equal marginals."""
    if correlation not in spec.correlations or index < 0:
        raise ValueError("Fault request is outside the frozen sweep")
    seed = int.from_bytes(sha256(f"{system.system_id}:{correlation}:{index}:{spec.base_seed}".encode()).digest()[:8], "big")
    rng = Random(seed)
    components = {name for domain in system.shared_domains for name in domain}
    components.update(system.candidates)
    components.update(service.provider for service in system.state.services.values())
    components.update(resource for resource in system.state.network.resources
                      if resource.startswith(("compute:", "power:")))
    groups = [tuple(domain) for domain in system.shared_domains]
    groups.extend((f"compute:{host}", f"power:{host}") for host in system.candidates[:2])
    selected = set()
    grouped = set()
    group_events = []
    for group in groups:
        common = rng.random() < spec.marginal_failure_probability
        use_common = rng.random() < correlation
        group_events.append({"components": group, "common_draw": common,
                             "common_channel": use_common})
        for name in group:
            grouped.add(name)
            if common if use_common else rng.random() < spec.marginal_failure_probability:
                selected.add(name)
    for name in sorted(components - grouped):
        if rng.random() < spec.marginal_failure_probability:
            selected.add(name)
    failed_nodes = frozenset(name for name in selected if name in system.state.network.nodes)
    unavailable = frozenset(name for name in selected if name in system.state.network.resources)
    task_ids = sorted(system.state.services)
    failed_tasks = frozenset({task_ids[index % len(task_ids)]})
    # A separate declared stress stratum tests total recovery-plane loss.
    stress = index == spec.faults_per_level - 1
    if stress:
        failed_nodes |= frozenset({system.state.services[task_ids[0]].source,
            *(service.provider for service in system.state.services.values())})
        failed_tasks = frozenset(task_ids)
    fault = FailureScenario(f"{system.system_id}:rho{correlation}:fault{index}",
        failed_uavs=failed_nodes, unavailable_resources=unavailable,
        failed_services=failed_tasks)
    details = {"seed": seed, "correlation": correlation, "index": index,
        "stratum": "structural_stress" if stress else "stochastic",
        "group_draws": group_events, "failed_components": sorted(selected),
        "failed_uavs": sorted(failed_nodes), "unavailable_resources": sorted(unavailable),
        "failed_services": sorted(failed_tasks)}
    return fault, details


def _extra_role(host: str, state: SimulationState) -> RecoveryRole:
    alt = sorted(state.network.nodes)[10]
    return RecoveryRole("R3", host, required_functions=(
        RequiredFunction("command_channel", (EntityRef(EntityKind.UAV, alt),)),
        RequiredFunction("compute", (EntityRef(EntityKind.INFRASTRUCTURE, f"compute:{host}"),)),
        RequiredFunction("energy", (EntityRef(EntityKind.INFRASTRUCTURE, f"power:{host}"),)),
    ))


def placement(system: GeneratedSystem, kind: str) -> str:
    """Pre-fault, topology-only host choice; no held-out failure outcomes enter."""
    if kind == "cost_aware":
        return min(system.candidates, key=lambda host: (system.candidates.index(host), host))
    if kind != "risk_diverse":
        raise ValueError("Unknown placement method")
    original = system.state.instances
    occupied = {item.role.host for item in original.values()}
    def score(host):
        role = _extra_role(host, system.state)
        overlap = sum(host in domain for domain in system.shared_domains)
        reachable_providers = sum(system.state.network.reachable(host, candidate.command_target)
            for service in system.state.services.values() for candidate in service.task.candidate_actions)
        return (overlap, -reachable_providers, host in occupied, host)
    return min(system.candidates, key=score)


def resource_cost(kind: str) -> dict[str, float | int]:
    """Synthetic incremental vector; no conversion between units is assumed."""
    if kind == "none":
        return {"credits": 0, "policy_bytes": 0, "cpu_fraction": 0.,
                "active_energy": 0., "standby_energy": 0., "coordination_bytes": 0}
    if kind == "active":
        return {"credits": 4, "policy_bytes": POLICY_BYTES, "cpu_fraction": .20,
                "active_energy": 2., "standby_energy": 0., "coordination_bytes": 32}
    if kind in ("seed", "cold"):
        return {"credits": 3, "policy_bytes": POLICY_BYTES, "cpu_fraction": .02,
                "active_energy": 0., "standby_energy": .5, "coordination_bytes": 16}
    raise ValueError("Unknown protection kind")


def _budget_feasible(cost: dict, spec: GeneratorSpec) -> bool:
    return (cost["credits"] <= spec.placement_credits
            and cost["policy_bytes"] <= spec.storage_bytes
            and cost["cpu_fraction"] <= spec.cpu_cap
            and cost["active_energy"] + cost["standby_energy"] <= spec.energy_cap)


def _provision(system: GeneratedSystem, kind: str, host: str | None) -> tuple[SimulationState, tuple[AssignRelay, ...]]:
    state, actions = system.state, system.actions
    if kind == "none":
        return state, actions
    assert host is not None
    if kind == "active":
        role = _extra_role(host, state)
        instance = ActiveInstance(role, "R3-original")
        state = replace(state,
            instances={**state.instances, "R3": instance},
            command_owners={**state.command_owners, "R3": instance.instance_id},
            services={key: replace(service, task=replace(service.task,
                responsible_role_ids=service.task.responsible_role_ids | {"R3"}))
                for key, service in state.services.items()})
        actions = (*actions, *(replace(action, actor=Actor("R3", "R3-original"),
            action_id=action.action_id.replace("R1:", "R3:"))
            for action in actions if action.actor.role_id == "R1"))
    elif kind in ("seed", "cold"):
        requirements = (RequiredFunction("compute", (EntityRef(EntityKind.INFRASTRUCTURE, f"compute:{host}"),)),
            RequiredFunction("energy", (EntityRef(EntityKind.INFRASTRUCTURE, f"power:{host}"),)),
            RequiredFunction("vault", (EntityRef(EntityKind.INFRASTRUCTURE, f"vault:{host}"),)))
        if kind == "seed":
            seed = RecoverySeed(host, seed_id="S3", bootstrap_roles=("R1",),
                                required_functions=requirements)
            state = replace(state, seeds={"S3": seed})
        else:
            standby = ActiveInstance(RecoveryRole("R1", host, required_functions=requirements), "C3")
            state = replace(state, standbys={"C3": standby})
    return state, actions


def _delivered(initial: SimulationState, failed: SimulationState) -> tuple[dict, MessageBus]:
    bus = MessageBus(MESSAGE)
    receivers = tuple({instance.role.host for instance in initial.instances.values()}
                      | {instance.role.host for instance in initial.standbys.values()}
                      | {seed.host for seed in initial.seeds.values()})
    publish_local_reports(failed, bus, FAILURE_TIME, receivers=receivers)
    bus.advance(FAILURE_TIME + 1, reachable=failed.network.reachable)
    views = {role: delivered_view(initial, role, bus, FAILURE_TIME + 1)
             for role in initial.instances}
    return views, bus


def _script(initial: SimulationState, actions: tuple[AssignRelay, ...], views: dict,
            *, mode: str, start: float = FAILURE_TIME + 1,
            task_ids: tuple[str, ...] | None = None,
            excluded: frozenset[str] = frozenset(),
            busy: dict[str, float] | None = None,
            eligible: frozenset[str] | None = None) -> tuple[TimedCommand, ...]:
    """One documented rule per arm; only delivered role-local views are read.

    ``liveness`` is the dependency-blind reassignment baseline: the assigned
    role acts while its own host is alive, and another role takes the task
    only when, in that role's own delivered view, every assigned role's host
    is silent (or the assigned role is in ``excluded`` because its rejection
    was delivered). The optional arguments let the retry wrapper reschedule
    one task after a delivered rejection: ``excluded`` roles are skipped,
    ``busy`` carries role/provider reservations of commands already started,
    and ``eligible`` limits takers to roles the rejection could reach.
    """
    if mode not in ("blind", "failover", "dependency", "liveness"):
        raise ValueError("Unknown response rule")
    commands = []
    role_free = {role: start for role in initial.instances}
    provider_free = {}
    for key, value in (busy or {}).items():
        if key.startswith("provider:"):
            provider_free[key.removeprefix("provider:")] = max(start, value)
        elif key in role_free:
            role_free[key] = max(start, value)
    durations = Durations()
    def without_role_dependencies(view):
        projected = view.projected
        return replace(projected, instances={key: replace(instance, role=replace(instance.role,
            required_functions=(), required_communication_targets=()))
            for key, instance in projected.instances.items()})
    for task_id in sorted(initial.services if task_ids is None else task_ids):
        service = initial.services[task_id]
        assigned = sorted(service.task.responsible_role_ids)
        others = sorted(set(initial.instances) - set(assigned))
        order = assigned if mode == "blind" else assigned + others
        order = [role for role in order if role not in excluded
                 and (eligible is None or role in eligible)]
        for role_id in order:
            view = views.get(role_id)
            if view is None or view.task_status.get(task_id) is not False:
                continue
            host = initial.instances[role_id].role.host
            if host not in view.reporters:
                continue
            transfer = None
            if role_id not in assigned:
                if mode == "blind":
                    continue
                if mode == "liveness" and any(
                        owner not in excluded and initial.instances[owner].role.host in view.reporters
                        for owner in assigned):
                    continue  # Assigned role still looks alive to this taker.
                transfer = ReassignTask(f"delegate:{task_id}:{role_id}",
                    Actor(role_id, initial.instances[role_id].instance_id), task_id, role_id)
                if mode == "dependency" and not available(view, role_id, transfer):
                    continue
                if (mode in ("failover", "liveness")
                        and not apply_action(without_role_dependencies(view), transfer).success):
                    continue
            for template in actions:
                if template.task_id != task_id or template.actor.role_id != role_id:
                    continue
                action = replace(template, actor=Actor(role_id, initial.instances[role_id].instance_id))
                if mode == "blind":
                    allowed = True  # Execution still checks actual dependency and authority.
                elif transfer is None:
                    allowed = (available(view, role_id, action) if mode == "dependency"
                               else apply_action(without_role_dependencies(view), action).success)
                else:
                    prospective = apply_action(view.projected if mode == "dependency"
                                               else without_role_dependencies(view), transfer)
                    allowed = prospective.success and apply_action(prospective.state, action).success
                if not allowed:
                    continue
                when = max(start, role_free[role_id], provider_free.get(action.provider, start))
                if transfer is not None:
                    commands.append(TimedCommand(when, transfer, 16))
                    when += durations.for_action(transfer)
                commands.append(TimedCommand(when, action, 32))
                end = when + durations.for_action(action)
                role_free[role_id] = provider_free[action.provider] = end
                break
            else:
                continue
            break
    return tuple(commands)


def _arch(arm: str, system: GeneratedSystem, policy: dict | None = None):
    active_host = (system.candidates[policy["active_index"]] if policy is not None
                   else placement(system, "risk_diverse"))
    standby_host = (system.candidates[policy["standby_index"]] if policy is not None
                    else placement(system, "risk_diverse"))
    if arm in ("BLIND_TWO", "SIMPLE_FAILOVER", "COHEAL_TWO"):
        return "none", None, "blind" if arm == "BLIND_TWO" else (
            "failover" if arm == "SIMPLE_FAILOVER" else "dependency")
    # Day-1 gate arms: same two original roles and hardware as COHEAL_TWO.
    if arm in ("LIVENESS_ONLY", "LIVENESS_RETRY"):
        return "none", None, "liveness"
    if arm == "COHEAL_RETRY":
        return "none", None, "dependency"
    if arm == "EXTRA_COST_AWARE":
        return "active", placement(system, "cost_aware"), "dependency"
    if arm in ("MAR_OPTIMIZED", "COHEAL_SAME_MAR"):
        return "active", active_host, "dependency"
    if arm in ("COLD_OPTIMIZED", "COHEAL_COLD"):
        return "cold", standby_host, "dependency"
    if arm == "COHEAL_SEED":
        return "seed", standby_host, "dependency"
    # Step 3b C2: central (GDRR-style) rule controllers; same Seed hardware as COHEAL_SEED.
    if arm in ("GDRR_RULE_ON_R1", "GDRR_RULE_PROTECTED_TL", "GDRR_RULE_REPLICATED"):
        return "seed", standby_host, "dependency"
    if arm == "GDRR_RULE_ON_R1_NOSEED":
        return "none", None, "dependency"
    raise ValueError("Unknown architecture")


RETRY_ARMS = ("LIVENESS_RETRY", "COHEAL_RETRY")
# Rejections caused only by reservation contention say nothing about the
# actor's capability, so they do not trigger a reassignment.
_LOCK_BLOCKERS = frozenset({"role_busy"})


def _rejections(events, script: tuple[TimedCommand, ...]) -> list[tuple[float, TimedCommand]]:
    """Commands that started-and-failed, were rejected, or were interrupted, in time order."""
    by_id = {command.action.action_id: command for command in script}
    found = []
    for event in events:
        command = by_id.get(event.subject)
        if command is None or not isinstance(command.action, (AssignRelay, ReassignTask)):
            continue
        failed = (event.kind in ("action_start_rejected", "action_interrupted")
                  or (event.kind == "action_completion" and event.blockers))
        codes = {blocker.code for blocker in event.blockers}
        if failed and codes and not codes <= _LOCK_BLOCKERS:
            found.append((event.time, command))
    return sorted(found, key=lambda item: (item[0], item[1].action.action_id))


def _reservations(events, script: tuple[TimedCommand, ...]) -> dict[str, float]:
    """Role and provider reservations of commands that actually started."""
    by_id = {command.action.action_id: command for command in script}
    busy: dict[str, float] = {}
    for event in events:
        command = by_id.get(event.subject)
        if event.kind != "action_start" or command is None or event.completion_time is None:
            continue
        action = command.action
        roles = ({action.actor.role_id, action.new_role_id} if isinstance(action, ReassignTask)
                 else {action.actor.role_id})
        keys = set(roles) | ({"provider:" + action.provider} if isinstance(action, AssignRelay) else set())
        for key in keys:
            busy[key] = max(busy.get(key, 0.), event.completion_time)
    return busy


def evaluate_case(system: GeneratedSystem, fault: FailureScenario, arm: str,
                  spec: GeneratorSpec, *, placement_policy: dict | None = None,
                  retry_detection_delay: float = MESSAGE.delay, central=None,
                  seed_detection_delay: float = 1.0, activation_scale: float = 1.0,
                  decision_retry: float | None = None) -> dict:
    """Evaluate one arm on one paired fault.

    Retry arms (``*_RETRY``) react to a rejected or interrupted command. The
    rejecting role learns of it locally, and a peer learns ``retry_detection_delay``
    seconds later if the rejecting host can reach it in the post-fault network.
    The peer then applies the arm's own rule to that one task. Only events up
    to the rejection time are used, and the appended commands start later, so
    re-running the timeline is causally equivalent to reacting online.

    ``central`` (Step 3b C2; default None = unchanged behaviour) is a central
    controller object: ``central.initial(script, initial, failed)`` filters the
    post-fault commands it can actually issue, and ``central.replan(state, time,
    bus, actions, script)`` returns its commands after a Seed rebuild.

    ``seed_detection_delay`` (s after the fault at which the Seed/cold attempt
    starts; default 1.0 = original) and ``activation_scale`` (multiplies every
    synthetic activation stage time and the transfer time; default 1.0 =
    original) exist for the Step 3b C2 sensitivity sweep only.
    ``decision_retry`` (s; default None = decide once): a rebuilt controller (central or
    the local R1 replacement) that finds no command it can issue from its delivered
    observations decides again this many seconds later (Step 3b Deviation 5; sweep only).
    """
    if retry_detection_delay < 0:
        raise ValueError("Retry detection delay must be nonnegative")
    if seed_detection_delay < 0 or activation_scale <= 0:
        raise ValueError("Seed detection delay must be nonnegative and activation scale positive")
    if (central is None) != (arm not in ("GDRR_RULE_ON_R1", "GDRR_RULE_PROTECTED_TL", "GDRR_RULE_ON_R1_NOSEED",
                                         "GDRR_RULE_REPLICATED")):
        raise ValueError("Central-rule arms require (only they accept) a central controller")
    kind, host, rule = _arch(arm, system, placement_policy)
    cost = resource_cost(kind)
    if not _budget_feasible(cost, spec):
        return {"arm": arm, "feasible_budget": False, "cost": cost,
                "placement": host, "outcome": None}
    initial, actions = _provision(system, kind, host)
    failed = apply_failure(initial, fault)
    immediate_roles = {action.actor.role_id for action in actions
                       if apply_action(failed, action).success}
    views, bus = _delivered(initial, failed)
    script = _script(initial, actions, views, mode=rule)
    if central is not None:
        script = central.initial(script, initial, failed)
    plans = {}
    activation = None
    if kind in ("seed", "cold"):
        if views["R1"].operational != 1:
            action = (Reconstruct("recover:R1", "S3", "R1", host, "R1-replacement", 1)
                      if kind == "seed" else
                      ActivateStandby("recover:R1", "R1", "C3", cold=True, host=host, energy_cost=1))
            script = (*script, TimedCommand(FAILURE_TIME + seed_detection_delay, action, 32, 16))
            activation = action
            base = ActivationStages(host, host, POLICY_BYTES, POLICY_BYTES)
            plans[action.action_id] = (base if activation_scale == 1.0 else replace(base,
                bandwidth_bytes_per_second=base.bandwidth_bytes_per_second / activation_scale,
                preparation=base.preparation * activation_scale, verification=base.verification * activation_scale,
                installation=base.installation * activation_scale,
                authorization=base.authorization * activation_scale,
                first_decision=base.first_decision * activation_scale))
    transfer_roles = set()
    for command in script:
        if not isinstance(command.action, ReassignTask):
            continue
        transferred = apply_action(failed, command.action)
        if transferred.success and any(apply_action(transferred.state, followup.action).success
            for followup in script if isinstance(followup.action, AssignRelay)
            and followup.action.task_id == command.action.task_id
            and followup.action.actor.role_id == command.action.new_role_id):
            transfer_roles.add(command.action.new_role_id)
    activation_actionable = bool(activation and actionable_activation(failed, activation,
        tuple(action for action in actions if action.actor.role_id == "R1")))
    def activated(state, time, action):
        publish_local_reports(state, bus, time, receivers=(host,))
    def first_decision(state, time, activation):
        bus.advance(time, reachable=state.network.reachable)
        if central is not None:
            return central.replan(state, time, bus, actions, script)
        view = delivered_view(state, "R1", bus, time, host_override=host)
        bound = tuple(replace(action, actor=Actor("R1", state.instances["R1"].instance_id))
                      for action in actions if action.actor.role_id == "R1")
        return _script(state, bound, {"R1": view}, mode="dependency", start=time)
    def run(commands):
        return run_timeline(initial, system.mission, commands,
            (TimedFailure(FAILURE_TIME, fault),), failure_time=FAILURE_TIME,
            horizon=HORIZON, critical_actions=(), lock_shared_resources=True,
            skip_redundant_activation=True,
            standby=StandbyCost(cost["policy_bytes"], 0, cost["standby_energy"]),
            activation_stages=plans, on_activation_complete=activated,
            on_first_decision=first_decision, decision_retry=decision_retry)
    timeline = run(script)
    retries = []
    if arm in RETRY_ARMS:
        handled: set[str] = set()
        tried: dict[str, set[str]] = {}
        for _ in range(4 * len(initial.instances) * len(initial.services)):
            pending = [(time, command) for time, command in _rejections(timeline.events, script)
                       if command.action.action_id not in handled]
            if not pending:
                break
            time, command = pending[0]
            handled.add(command.action.action_id)
            action = command.action
            role = action.new_role_id if isinstance(action, ReassignTask) else action.actor.role_id
            tried.setdefault(action.task_id, set()).add(role)
            source = initial.instances[role].role.host
            eligible = frozenset(name for name, item in initial.instances.items()
                                 if name not in tried[action.task_id]
                                 and failed.network.reachable(source, item.role.host))
            extra = _script(initial, actions, views, mode=rule,
                start=time + retry_detection_delay, task_ids=(action.task_id,),
                excluded=frozenset(tried[action.task_id]),
                busy=_reservations(timeline.events, script), eligible=eligible)
            retries.append({"rejected": action.action_id, "rejected_at": time,
                "notified_roles": sorted(eligible),
                "reassigned_commands": [item.action.action_id for item in extra]})
            if extra:
                script = (*script, *extra)
                timeline = run(script)
    notification_bytes = 16 * sum(len(item["notified_roles"]) for item in retries)
    outcome = {"mission_loss": timeline.cumulative_mission_loss,
        "restored": timeline.time_to_full_mission is not None,
        "recovery_delay": timeline.time_to_full_mission,
        "actionable": bool(immediate_roles or transfer_roles or activation_actionable),
        # Measured immediately after the fault, BEFORE any activation.
        "operational_roles_post_fault": sum(operationally_available(item.role, failed.network)
                                           for item in failed.instances.values()),
        # Measured at the horizon, after any Seed/cold activation.
        "operational_roles_at_horizon": len(timeline.samples[-1].operational_roles),
        "surviving_actionable_roles": len(immediate_roles | transfer_roles),
        "disabled_recovery_roles": sum(not operationally_available(item.role, failed.network)
                                       for item in failed.instances.values()),
        "disabled_tasks": sum(not failed.service_up(task) for task in failed.services),
        "failed_assignments": sum(failed.task_feasibility(task).assignments[index].infeasible_assignment
            for task in failed.services for index in range(len(failed.task_feasibility(task).assignments))),
        "unresolved_tasks": [task for task in failed.services
            if not timeline.services_available_at_horizon[task]],
        "runtime": asdict(timeline.runtime),
        "message_bytes": bus.sent_bytes + notification_bytes,
        "retry_notification_bytes": notification_bytes, "retries": retries,
        "selected_commands": [command.action.action_id for command in script],
        "events": [asdict(event) for event in timeline.events]}
    return {"arm": arm, "feasible_budget": True, "cost": cost,
            "placement": host, "rule": rule, "outcome": outcome}


def fit_placement_policy(development: list[GeneratedSystem], spec: GeneratorSpec) -> dict:
    """Fit only host rank on development systems; frozen before validation/test."""
    if not development:
        raise ValueError("A development family is required for placement")
    scores = {"active": [0] * len(development[0].candidates),
              "standby": [0] * len(development[0].candidates)}
    for system in development:
        for rho in spec.correlations:
            for index in range(spec.faults_per_level):
                fault, _ = sample_fault(system, spec, rho, index)
                for host_index, host in enumerate(system.candidates):
                    for kind in ("active", "standby"):
                        actual_kind = "active" if kind == "active" else "seed"
                        state, actions = _provision(system, actual_kind, host)
                        failed = apply_failure(state, fault)
                        if kind == "active":
                            success = any(action.actor.role_id == "R3" and
                                          apply_action(failed, action).success for action in actions)
                        else:
                            activation = Reconstruct("fit:R1", "S3", "R1", host,
                                                     "R1-fit-replacement", 1)
                            success = actionable_activation(failed, activation,
                                tuple(action for action in actions if action.actor.role_id == "R1"))
                        scores[kind][host_index] += int(success)
    return {"active_index": max(range(len(scores["active"])),
                                key=lambda index: (scores["active"][index], -index)),
            "standby_index": max(range(len(scores["standby"])),
                                 key=lambda index: (scores["standby"][index], -index)),
            "development_coverage_scores": scores}


def _self_blocking(system: GeneratedSystem) -> int:
    count = 0
    for service in system.state.services.values():
        target = service.task.target
        for role_id in service.task.responsible_role_ids:
            role = system.state.instances[role_id].role
            if any(function.alternatives and all(alt == target for alt in function.alternatives)
                   for function in role.required_functions):
                count += 1
    return count


def _system_spec(system: GeneratedSystem) -> dict:
    state = system.state
    return {"system_id": system.system_id, "split": system.split,
        "size": system.size, "family": system.family, "graph_digest": system.graph_digest,
        "nodes": sorted(state.network.nodes),
        "directed_links": [(link.source, link.target) for link in state.network.links],
        "resources": {name: asdict(resource) for name, resource in state.network.resources.items()},
        "recovery_roles": {name: {"host": instance.role.host,
            "required_functions": [asdict(function) for function in instance.role.required_functions]}
            for name, instance in state.instances.items()},
        "tasks": {name: {"target": asdict(service.task.target), "provider": service.provider,
            "responsible_roles": sorted(service.task.responsible_role_ids),
            "candidate_actions": [asdict(action) for action in service.task.candidate_actions]}
            for name, service in state.services.items()},
        "candidate_hosts": system.candidates, "shared_domains": system.shared_domains,
        "budgets": [{"host": host, "resource": resource, "amount": amount}
                    for (host, resource), amount in state.budgets.items()],
        "baseline_available": all(state.service_up(task) for task in state.services),
        "self_blocking_assignments_before_fault": _self_blocking(system)}


def _interval(values: list[float], seed: int) -> dict:
    """Percentile bootstrap over independent system-level values."""
    if not values:
        return {"mean": None, "ci95": None, "n_systems": 0}
    rng = Random(seed)
    estimates = sorted(mean(rng.choice(values) for _ in values) for _ in range(1000))
    return {"mean": mean(values), "ci95": [estimates[24], estimates[974]],
            "n_systems": len(values)}


def _summarize(rows: list[dict], spec: GeneratorSpec) -> dict:
    held = [row for row in rows if row["split"] == "held_out"
            and row["fault_details"]["stratum"] == "stochastic"]
    output = {}
    for rho in spec.correlations:
        output[str(rho)] = {}
        level = [row for row in held if row["correlation"] == rho]
        for arm in ARMS:
            selected = [row for row in level if row["arm"] == arm]
            feasible = [row for row in selected if row["result"]["feasible_budget"]]
            by_system = {}
            for row in feasible:
                by_system.setdefault(row["system_id"], []).append(row)
            losses = [mean(item["result"]["outcome"]["mission_loss"] for item in group)
                      for group in by_system.values()]
            survivability = [mean(item["result"]["outcome"]["actionable"] for item in group)
                             for group in by_system.values()]
            output[str(rho)][arm] = {"instances": len(by_system),
                "fault_pairs": len(feasible), "budget_infeasible": len(selected)-len(feasible),
                "mission_loss": _interval(losses, spec.base_seed + int(rho*1000)),
                "actionable_survivability": _interval(survivability, spec.base_seed + int(rho*1000)+1),
                "restoration_successes": sum(item["result"]["outcome"]["restored"] for item in feasible),
                "restoration_trials": len(feasible),
                "recovery_delay_mean_successes_only": (mean(item["result"]["outcome"]["recovery_delay"]
                    for item in feasible if item["result"]["outcome"]["recovery_delay"] is not None)
                    if any(item["result"]["outcome"]["restored"] for item in feasible) else None),
                "resource_vector": (feasible[0]["result"]["cost"] if feasible else resource_cost(
                        "none" if arm in ARMS[:3] else "active" if arm in ARMS[3:5] or arm == "COHEAL_SAME_MAR"
                        else "seed" if arm == "COHEAL_SEED" else "cold")),
                "failed_assignments": sum(item["result"]["outcome"]["failed_assignments"] for item in feasible),
                "disabled_roles": sum(item["result"]["outcome"]["disabled_recovery_roles"] for item in feasible),
                "unresolved_tasks": sum(len(item["result"]["outcome"]["unresolved_tasks"]) for item in feasible),
                "execution_energy": sum(item["result"]["outcome"]["runtime"]["execution_energy"] for item in feasible),
                "activation_energy": sum(item["result"]["outcome"]["runtime"]["bootstrap_energy"]
                                         + item["result"]["outcome"]["runtime"]["failover_energy"] for item in feasible),
                "communication_bytes": sum(item["result"]["outcome"]["runtime"]["communication_bytes"]
                                           + item["result"]["outcome"]["message_bytes"] for item in feasible),
                "wall_seconds": sum(item["measured_wall_seconds"] for item in selected)}
        for lhs, rhs in (("COHEAL_TWO", "SIMPLE_FAILOVER"),
                         ("COHEAL_SAME_MAR", "MAR_OPTIMIZED"),
                         ("COHEAL_SEED", "COHEAL_COLD")):
            pair = {(item["system_id"], item["fault_index"]): item for item in level
                    if item["arm"] == rhs and item["result"]["feasible_budget"]}
            diffs = {}
            ties = wins = losses = 0
            for item in level:
                if item["arm"] != lhs or not item["result"]["feasible_budget"]:
                    continue
                other = pair.get((item["system_id"], item["fault_index"]))
                if other is None:
                    continue
                delta = item["result"]["outcome"]["mission_loss"] - other["result"]["outcome"]["mission_loss"]
                diffs.setdefault(item["system_id"], []).append(delta)
                wins += delta < -1e-9
                losses += delta > 1e-9
                ties += abs(delta) <= 1e-9
            output[str(rho)][f"PAIR:{lhs}-minus-{rhs}"] = {
                "paired_difference": _interval([mean(group) for group in diffs.values()], spec.base_seed+71),
                "wins": wins, "ties": ties, "losses": losses}
    return output


def run_correlated_resilience(spec: GeneratorSpec = GeneratorSpec()) -> dict:
    frozen = manifest(spec)
    systems = [generate_system(entry, spec) for split in frozen for entry in frozen[split]]
    placement_policy = fit_placement_policy(
        [system for system in systems if system.split == "development"], spec)
    all_digests = [system.graph_digest for system in systems]
    if len(all_digests) != len(set(all_digests)):
        raise AssertionError("Underlying dependency graphs overlap across splits")
    system_specs = [_system_spec(system) for system in systems]
    rows = []
    proactive = []
    for system in systems:
        for correlation in spec.correlations:
            for index in range(spec.faults_per_level):
                fault, fault_details = sample_fault(system, spec, correlation, index)
                for arm in ARMS:
                    wall, cpu = perf_counter(), process_time()
                    result = evaluate_case(system, fault, arm, spec,
                                           placement_policy=placement_policy)
                    rows.append({"split": system.split, "system_id": system.system_id,
                        "size": system.size, "family": system.family,
                        "graph_digest": system.graph_digest, "correlation": correlation,
                        "fault_index": index, "fault_details": fault_details,
                        "arm": arm, "result": result,
                        "measured_wall_seconds": perf_counter()-wall,
                        "measured_cpu_seconds": process_time()-cpu})
                if (system.split == "held_out" and _self_blocking(system)
                        and fault_details["stratum"] == "stochastic"):
                    changed = replace(system.state, services={task_id: replace(service,
                        task=replace(service.task, responsible_role_ids=(
                            service.task.responsible_role_ids | {"R2"}
                            if any(service.task.target in function.alternatives and
                                   len(function.alternatives) == 1
                                   for role_id in service.task.responsible_role_ids
                                   for function in system.state.instances[role_id].role.required_functions)
                            else service.task.responsible_role_ids)))
                        for task_id, service in system.state.services.items()})
                    counterfactual = evaluate_case(replace(system, state=changed), fault,
                        "COHEAL_TWO", spec, placement_policy=placement_policy)
                    baseline = next(row["result"] for row in reversed(rows)
                        if row["system_id"] == system.system_id and row["correlation"] == correlation
                        and row["fault_index"] == index and row["arm"] == "COHEAL_TWO")
                    proactive.append({"system_id": system.system_id, "correlation": correlation,
                        "fault_index": index, "baseline_loss": baseline["outcome"]["mission_loss"],
                        "static_pregrant_loss": counterfactual["outcome"]["mission_loss"],
                        "delta": counterfactual["outcome"]["mission_loss"]
                                 - baseline["outcome"]["mission_loss"]})
    strata = {}
    held_stochastic = [row for row in rows if row["split"] == "held_out"
                       and row["fault_details"]["stratum"] == "stochastic"]
    for size in spec.sizes:
        for family in ("diverse", "shared_risk"):
            for rho in spec.correlations:
                key = f"{size}:{family}:{rho}"
                strata[key] = {arm: {
                    "systems": len({row["system_id"] for row in held_stochastic
                        if row["size"] == size and row["family"] == family
                        and row["correlation"] == rho and row["arm"] == arm}),
                    "mission_loss_mean": (mean(group) if (group := [row["result"]["outcome"]["mission_loss"]
                        for row in held_stochastic if row["size"] == size and row["family"] == family
                        and row["correlation"] == rho and row["arm"] == arm
                        and row["result"]["feasible_budget"]]) else None),
                    "restoration_successes": sum(row["result"]["outcome"]["restored"]
                        for row in held_stochastic if row["size"] == size and row["family"] == family
                        and row["correlation"] == rho and row["arm"] == arm
                        and row["result"]["feasible_budget"])} for arm in ARMS}
    summary_result = _summarize(rows, spec)
    budget_profiles = {"base": spec,
        "cpu_tight": replace(spec, cpu_cap=min(spec.cpu_cap, .10)),
        "storage_tight": replace(spec, storage_bytes=min(spec.storage_bytes, POLICY_BYTES-1)),
        "expanded": replace(spec, placement_credits=max(spec.placement_credits, 8),
                            storage_bytes=max(spec.storage_bytes, POLICY_BYTES*2),
                            cpu_cap=max(spec.cpu_cap, .4), energy_cap=max(spec.energy_cap, 5.))}
    budget_sensitivity = {name: {arm: {"feasible": _budget_feasible(resource_cost(
        "none" if arm in ARMS[:3] else "active" if arm in ARMS[3:5] or arm == "COHEAL_SAME_MAR"
        else "seed" if arm == "COHEAL_SEED" else "cold"), profile),
        "mission_loss_if_feasible": (summary_mid[arm]["mission_loss"]["mean"] if
            _budget_feasible(resource_cost("none" if arm in ARMS[:3] else "active"
                if arm in ARMS[3:5] or arm == "COHEAL_SAME_MAR"
                else "seed" if arm == "COHEAL_SEED" else "cold"), profile) else None)}
        for arm in ARMS} for name, profile in budget_profiles.items()
        for summary_mid in (summary_result[str(spec.correlations[len(spec.correlations)//2])],)}
    return {"label": "Phase 11A synthetic generated-system paired comparison",
        "generator": asdict(spec), "manifest": frozen, "systems": system_specs,
        "placement_policy": placement_policy,
        "rows": rows, "summary": summary_result, "strata": strata,
        "budget_sensitivity": budget_sensitivity,
        "self_blocking_before_fault": {"systems_with_vulnerability": sum(
            item["self_blocking_assignments_before_fault"] > 0 for item in system_specs
            if item["split"] == "held_out"),
            "held_out_systems": sum(item["split"] == "held_out" for item in system_specs),
            "assignments": sum(item["self_blocking_assignments_before_fault"] for item in system_specs
                               if item["split"] == "held_out")},
        "static_pregrant_counterfactuals": proactive,
        "static_pregrant_summary": {"trials": len(proactive),
            "improved": sum(row["delta"] < -1e-9 for row in proactive),
            "worsened": sum(row["delta"] > 1e-9 for row in proactive),
            "mean_loss_delta": mean(row["delta"] for row in proactive) if proactive else None},
        "assumptions": {"independent_unit": "generated system identity; fault draws are paired repeated measures",
            "marginal_failures": "each component Bernoulli marginal equals configured p under common/individual mixture; structural stress is separate",
            "authority": "simulated exclusive permits; no distributed protocol",
            "policy": "fixed deterministic local rules; no QMIX retraining or offline oracle policy",
            "costs": "synthetic increments; measured process CPU/wall time is separate",
            "time": "fault at 2 s, delivered reports at 3 s, horizon 10 s after fault",
            "placement": "host rank maximizes development actionable coverage for active or standby; cheapest host is separate comparator; frozen before validation/test",
            "cold_seed": "same host, image, activation stages, authority, and deterministic first decision",
            "statistics": "1000 percentile bootstrap replicates over generated systems; descriptive small sample"}}


def _svg(title: str, xlabel: str, ylabel: str, series: dict[str, list[tuple[float, float]]]) -> str:
    colors = ("#2563eb", "#dc2626", "#059669", "#9333ea", "#ea580c", "#0891b2")
    points = [point for values in series.values() for point in values]
    xmin = min((x for x, _ in points), default=0.)
    xmax = max((x for x, _ in points), default=1.)
    ymin = min((y for _, y in points), default=0.)
    ymax = max((y for _, y in points), default=1.)
    if xmax == xmin:
        xmax = xmin + 1
    if ymax == ymin:
        ymax = ymin + 1
    def xy(point):
        x, y = point
        return (70 + 570 * (x-xmin)/(xmax-xmin), 380 - 300 * (y-ymin)/(ymax-ymin))
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="850" height="440" viewBox="0 0 850 440">',
        '<rect width="850" height="440" fill="white"/>',
        f'<text x="70" y="30" font-size="18">{title}</text>',
        '<path d="M70 80 V380 H640" fill="none" stroke="#111"/>',
        f'<text x="330" y="425" font-size="13">{xlabel}</text>',
        f'<text x="8" y="70" font-size="13">{ylabel}</text>',
        f'<text x="70" y="400" font-size="11">{xmin:.2f}</text>',
        f'<text x="610" y="400" font-size="11">{xmax:.2f}</text>',
        f'<text x="28" y="85" font-size="11">{ymax:.2f}</text>',
        f'<text x="28" y="380" font-size="11">{ymin:.2f}</text>']
    for index, (name, values) in enumerate(series.items()):
        color = colors[index % len(colors)]
        ordered = sorted(values)
        path = " ".join(f"{x:.1f},{y:.1f}" for x,y in map(xy, ordered))
        body.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        for point in ordered:
            x,y = xy(point)
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
        body.append(f'<text x="660" y="{94+index*22}" font-size="12" fill="{color}">{name}</text>')
    body.append('</svg>')
    return "\n".join(body)


def save_correlated_resilience(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "generator_spec.json").write_text(json.dumps(report["generator"], indent=2), encoding="utf-8")
    (output / "split_manifest.json").write_text(json.dumps(report["manifest"], indent=2), encoding="utf-8")
    (output / "systems.json").write_text(json.dumps(report["systems"], indent=2), encoding="utf-8")
    (output / "results.jsonl").write_text("\n".join(json.dumps(row, allow_nan=False)
        for row in report["rows"]) + "\n", encoding="utf-8")
    compact = {key: value for key, value in report.items() if key not in ("systems", "rows")}
    (output / "summary.json").write_text(json.dumps(compact, indent=2, allow_nan=False), encoding="utf-8")
    lines = [report["label"], f"systems={len(report['systems'])} rows={len(report['rows'])}",
             f"placement_policy={report['placement_policy']}",
             "rho | arm | loss mean [system-bootstrap 95% CI] | actionable mean | restorations"]
    for rho, arms in report["summary"].items():
        for arm in ARMS:
            value = arms[arm]
            loss = value["mission_loss"]
            lines.append(f"{rho} | {arm} | {loss['mean']} {loss['ci95']} | "
                         f"{value['actionable_survivability']['mean']} | "
                         f"{value['restoration_successes']}/{value['restoration_trials']}")
        for key, value in arms.items():
            if key.startswith("PAIR:"):
                lines.append(f"{rho} | {key} | {value['paired_difference']} "
                             f"wins/ties/losses={value['wins']}/{value['ties']}/{value['losses']}")
    (output / "report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    # Retain negative failures and informative paired contrasts without dropping
    # any row from the complete JSONL file.
    held = [row for row in report["rows"] if row["split"] == "held_out"]
    examples = [row for row in held if row["arm"] in
        ("SIMPLE_FAILOVER", "COHEAL_TWO", "MAR_OPTIMIZED", "COHEAL_SEED", "COHEAL_COLD")
        and (row["fault_details"]["stratum"] == "structural_stress" or
             row["result"]["outcome"] and not row["result"]["outcome"]["restored"])][:30]
    (output / "representative_traces.json").write_text(json.dumps(examples, indent=2,
        allow_nan=False), encoding="utf-8")
    matched = {}
    for row in held:
        matched.setdefault((row["system_id"], row["correlation"], row["fault_index"]), {})[row["arm"]] = row
    case_studies = {}
    for label, predicate, names in (
        ("fixed_hardware_dependency_gain", lambda pair: pair["COHEAL_TWO"]["result"]["outcome"]["mission_loss"]
            < pair["SIMPLE_FAILOVER"]["result"]["outcome"]["mission_loss"],
            ("SIMPLE_FAILOVER", "COHEAL_TWO")),
        ("optimized_mar_gain", lambda pair: pair["MAR_OPTIMIZED"]["result"]["outcome"]["mission_loss"]
            < pair["COHEAL_TWO"]["result"]["outcome"]["mission_loss"],
            ("COHEAL_TWO", "MAR_OPTIMIZED", "COHEAL_SAME_MAR")),
        ("all_architectures_fail", lambda pair: all(not row["result"]["outcome"]["restored"]
            for row in pair.values()), ("SIMPLE_FAILOVER", "COHEAL_TWO", "MAR_OPTIMIZED",
                                   "COHEAL_SEED", "COHEAL_COLD")),
        ("seed_cold_parity", lambda pair: pair["COHEAL_SEED"]["result"]["outcome"]["mission_loss"]
            == pair["COHEAL_COLD"]["result"]["outcome"]["mission_loss"],
            ("COHEAL_SEED", "COHEAL_COLD"))):
        selected = next((pair for _, pair in sorted(matched.items()) if predicate(pair)), None)
        case_studies[label] = [selected[name] for name in names] if selected else []
    (output / "case_studies.json").write_text(json.dumps(case_studies, indent=2,
        allow_nan=False), encoding="utf-8")
    figure = output / "figures"
    figure.mkdir()
    summary = report["summary"]
    rho = [float(value) for value in summary]
    primary = ("SIMPLE_FAILOVER", "COHEAL_TWO", "MAR_OPTIMIZED", "COLD_OPTIMIZED",
               "COHEAL_SEED", "COHEAL_COLD")
    for filename, title, key, ylabel in (
        ("mission_loss.svg", "Mission loss versus correlation", "mission_loss", "Weighted mission loss"),
        ("survivability.svg", "Actionable survivability versus correlation",
         "actionable_survivability", "Actionable fraction")):
        series = {arm: [(value, summary[str(value)][arm][key]["mean"])
                        for value in rho if summary[str(value)][arm][key]["mean"] is not None]
                  for arm in primary}
        (figure / filename).write_text(_svg(title, "Correlation mixture", ylabel, series), encoding="utf-8")
    differences = {name: [(value, summary[str(value)][name]["paired_difference"]["mean"])
                          for value in rho if summary[str(value)][name]["paired_difference"]["mean"] is not None]
                   for name in summary[str(rho[0])] if name.startswith("PAIR:")}
    (figure / "paired_differences.svg").write_text(_svg("Paired CoHeal-minus-baseline loss",
        "Correlation mixture", "Loss difference", differences), encoding="utf-8")
    middle = str(rho[len(rho)//2])
    resources = {arm: [(
        summary[middle][arm]["resource_vector"]["active_energy"]
        + summary[middle][arm]["resource_vector"]["standby_energy"],
        summary[middle][arm]["mission_loss"]["mean"])]
        for arm in primary if summary[middle][arm]["mission_loss"]["mean"] is not None}
    (figure / "resource_vs_loss.svg").write_text(_svg("Synthetic provisioned energy versus loss",
        "Synthetic energy units per horizon", "Weighted mission loss", resources), encoding="utf-8")


def audit_recovery_search(spec: GeneratorSpec) -> dict:
    """Bounded untimed two-role reachability on frozen held-out systems only."""
    rows = []
    for entry in manifest(spec)["held_out"]:
        system = generate_system(entry, spec)
        for rho in spec.correlations:
            for index in range(spec.faults_per_level):
                fault, details = sample_fault(system, spec, rho, index)
                failed = apply_failure(system.state, fault)
                blocked = frozenset(task for task in failed.services if not failed.service_up(task))
                if any(not failed.network.is_operational(failed.services[task].source)
                       or not failed.network.is_operational(failed.services[task].destination)
                       for task in blocked):
                    status, witness, explored, reasons = "STRUCTURALLY_UNRECOVERABLE", [], 0, ["mission_endpoint_down"]
                elif not blocked:
                    status, witness, explored, reasons = "NO_BLOCKED_TASKS", [], 0, []
                else:
                    transfers = tuple(ReassignTask(f"search:{task}:{role}",
                        Actor(role, failed.instances[role].instance_id), task, role)
                        for task in failed.services for role in failed.instances)
                    result = search_recovery(failed, (*system.actions, *transfers),
                        blocked_tasks=blocked, max_depth=3, max_states=64,
                        model_complete=True)
                    status = result.status.value
                    witness = [event.action_id for event in result.witness]
                    explored = result.explored_states
                    reasons = list(result.reasons)
                rows.append({"system_id": system.system_id, "size": system.size,
                    "family": system.family, "rho": rho, "fault_index": index,
                    "stratum": details["stratum"], "blocked_tasks": sorted(blocked),
                    "status": status, "witness": witness,
                    "explored_states": explored, "reasons": reasons})
    return {"label": "Bounded untimed search for the two-original-role hardware only",
        "rows": rows, "counts": {status: sum(row["status"] == status for row in rows)
            for status in sorted({row["status"] for row in rows})},
        "limitations": "A witness restores any one blocked task; bounds can be inconclusive and do not certify timed full-mission restoration."}
