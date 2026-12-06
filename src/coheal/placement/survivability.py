"""Scenario-derived actionable recovery survivability and fixed Seed placement."""

from dataclasses import dataclass, replace

from coheal.core.dependencies import operationally_available
from coheal.placement.coverage import exact_placement, greedy_placement
from coheal.simulation.actions import Actor, AssignRelay, Blocker, Reconstruct, apply_action
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.state import SimulationState


@dataclass(frozen=True)
class SeedCandidate:
    seed_id: str
    cost: float
    hosts: tuple[str, ...]
    bootstrap_energy: int = 1


@dataclass(frozen=True)
class CriticalActionCheck:
    task_id: str
    action_id: str
    feasible: bool
    blockers: tuple[Blocker, ...]


@dataclass(frozen=True)
class HostEvaluation:
    seed_id: str
    host: str
    role_id: str
    bootstrap: Reconstruct
    bootstrap_feasible: int
    actionable: int
    bootstrap_blockers: tuple[Blocker, ...]
    replacement_operational: bool | None
    replacement_authorized: bool | None
    critical_actions: tuple[CriticalActionCheck, ...]
    reason: str


@dataclass(frozen=True)
class ScenarioEvaluation:
    failure: FailureScenario
    required_tasks: tuple[tuple[str, tuple[str, ...]], ...]
    pairs: tuple[HostEvaluation, ...]

    @property
    def requires_reconstruction(self) -> bool:
        return bool(self.required_tasks)

    def alpha(self, seed_id: str) -> int:
        return max((pair.actionable for pair in self.pairs if pair.seed_id == seed_id), default=0)

    def ars(self, deployed: tuple[str, ...]) -> int:
        return max((self.alpha(seed_id) for seed_id in deployed), default=0)


@dataclass(frozen=True)
class PlacementEvaluation:
    feasible: bool
    selected: tuple[str, ...]
    total_cost: float | None
    covered: tuple[str, ...]
    uncovered: tuple[str, ...]
    uncoverable: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlacementStudy:
    scenarios: tuple[ScenarioEvaluation, ...]
    candidates: tuple[SeedCandidate, ...]
    exact: PlacementEvaluation
    greedy: PlacementEvaluation

    def matrix(self) -> dict[str, dict[str, int]]:
        return {seed.seed_id: {case.failure.scenario_id: case.alpha(seed.seed_id)
                               for case in self.scenarios}
                for seed in self.candidates}


def _required_tasks(state: SimulationState) -> dict[str, tuple[str, ...]]:
    required = {}
    for role_id, instance in sorted(state.instances.items()):
        if (operationally_available(instance.role, state.network)
                and state.command_owners.get(role_id) == instance.instance_id):
            continue
        pending = tuple(task_id for task_id, service in sorted(state.services.items())
                        if role_id in service.task.responsible_role_ids and not state.service_up(task_id))
        if pending:
            required[role_id] = pending
    return required


def _evaluate_host(
    state: SimulationState, candidate: SeedCandidate, host: str, role_id: str,
    tasks: tuple[str, ...], actions: tuple[AssignRelay, ...],
) -> HostEvaluation:
    used_ids = {instance_id for role, instance_id in state.used_instances if role == role_id}
    index = 1
    while f"placement-{index}" in used_ids:
        index += 1
    instance_id = f"placement-{index}"
    bootstrap = Reconstruct(f"bootstrap:{candidate.seed_id}:{host}:{role_id}",
                            candidate.seed_id, role_id, host, instance_id, candidate.bootstrap_energy)
    result = apply_action(state, bootstrap)
    if not result.success:
        return HostEvaluation(candidate.seed_id, host, role_id, bootstrap, 0, 0,
                              result.event.blockers, None, None, (), "bootstrap_blocked")

    after = result.state
    role = after.instances[role_id].role
    operational = operationally_available(role, after.network)
    authorized = after.command_owners.get(role_id) == instance_id
    checks = []
    for action in actions:
        if action.task_id in tasks and action.actor.role_id == role_id:
            # Test the action against the immediate replacement. Discard its effects.
            check = apply_action(after, replace(action, actor=Actor(role_id, instance_id)))
            checks.append(CriticalActionCheck(action.task_id, action.action_id,
                                              check.success, check.event.blockers))
    actionable = int(operational and authorized and any(check.feasible for check in checks))
    if not tasks:
        reason = "no_relevant_pending_task_for_lost_role"
    elif not operational:
        reason = "replacement_unavailable"
    elif not authorized:
        reason = "replacement_unauthorized"
    elif not checks:
        reason = "no_configured_critical_action"
    else:
        reason = "actionable" if actionable else "critical_actions_blocked"
    return HostEvaluation(candidate.seed_id, host, role_id, bootstrap, 1, actionable,
                          (), operational, authorized, tuple(checks), reason)


def evaluate_scenarios(
    baseline: SimulationState,
    candidates: tuple[SeedCandidate, ...],
    failures: tuple[FailureScenario, ...],
    critical_actions: tuple[AssignRelay, ...],
) -> tuple[ScenarioEvaluation, ...]:
    """Evaluate a fixed catalog without optimizing a deployment."""
    costs = {candidate.seed_id: candidate.cost for candidate in candidates}
    if len(costs) != len(candidates) or len({fault.scenario_id for fault in failures}) != len(failures):
        raise ValueError("Seed and scenario IDs must be unique")
    for candidate in candidates:
        if candidate.seed_id not in baseline.seeds:
            raise ValueError(f"Unknown Seed: {candidate.seed_id}")
        if len(set(candidate.hosts)) != len(candidate.hosts) or not set(candidate.hosts) <= baseline.network.nodes.keys():
            raise ValueError(f"Invalid candidate hosts for {candidate.seed_id}")
        if type(candidate.bootstrap_energy) is not int or candidate.bootstrap_energy < 0:
            raise ValueError("Bootstrap energy must be a nonnegative integer")
        if not set(baseline.seeds[candidate.seed_id].bootstrap_roles) <= baseline.instances.keys():
            raise ValueError(f"Unknown bootstrap role for {candidate.seed_id}")

    scenarios = []
    for failure in failures:
        state = apply_failure(baseline, failure)
        required = _required_tasks(state)
        pairs = []
        for candidate in candidates:
            seed = state.seeds[candidate.seed_id]
            single_seed = replace(state, seeds={candidate.seed_id: seed})
            for host in sorted(candidate.hosts):
                for role_id in sorted(set(seed.bootstrap_roles)):
                    pairs.append(_evaluate_host(single_seed, candidate, host, role_id,
                                                required.get(role_id, ()), critical_actions))
        scenarios.append(ScenarioEvaluation(failure, tuple(required.items()), tuple(pairs)))
    return tuple(scenarios)


def evaluate_placement(
    baseline: SimulationState,
    candidates: tuple[SeedCandidate, ...],
    failures: tuple[FailureScenario, ...],
    critical_actions: tuple[AssignRelay, ...],
) -> PlacementStudy:
    """Evaluate and optimize under the paper's existential scenario obligation."""
    scenarios = evaluate_scenarios(baseline, candidates, failures, critical_actions)
    costs = {candidate.seed_id: candidate.cost for candidate in candidates}

    obligations = {case.failure.scenario_id for case in scenarios if case.requires_reconstruction}
    coverage = {seed_id: {case.failure.scenario_id for case in scenarios if case.alpha(seed_id)}
                for seed_id in costs}
    missing = obligations - set().union(*coverage.values())

    def report(solver) -> PlacementEvaluation:
        result = solver(costs, coverage, obligations)
        if result is None:
            return PlacementEvaluation(False, (), None, (),
                                       tuple(sorted(obligations)), tuple(sorted(missing)))
        return PlacementEvaluation(True, result.selected, result.total_cost,
                                   tuple(sorted(result.covered_scenarios)),
                                   tuple(sorted(obligations - result.covered_scenarios)))

    return PlacementStudy(scenarios, candidates,
                          report(exact_placement), report(greedy_placement))
