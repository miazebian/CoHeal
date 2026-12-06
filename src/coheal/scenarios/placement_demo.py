"""Deterministic five-UAV placement example and stress cases."""

from dataclasses import asdict, replace

from coheal.core.dependencies import EntityKind, EntityRef, RequiredFunction
from coheal.core.network import InfrastructureResource, Link
from coheal.placement.survivability import SeedCandidate, evaluate_placement
from coheal.reconstruction.authority import AuthorityPermits
from coheal.scenarios.five_uav import make_five_uav_scenario
from coheal.scenarios.recovery_demo import make_recovery_case
from coheal.simulation.actions import Actor
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.search import search_recovery


def make_placement_case():
    baseline, _, relay, route_d5 = make_recovery_case()
    network = make_five_uav_scenario().network
    cross_links = (Link("D2", "D1"), Link("D1", "D2"))
    route_d2 = Link("D4", "D2")
    network = replace(network, links=network.links + cross_links, resources={
        **network.resources, "S2_storage": InfrastructureResource("S2_storage", "D2"),
    })
    service = baseline.services[relay.task_id]
    relay_action = service.task.candidate_actions[0]
    second_action = replace(relay_action, action_id="configure_D2_relay", command_target="D2")
    task = replace(service.task, candidate_actions=(relay_action, second_action))
    s5 = baseline.seeds["S5"]
    s2 = replace(s5, host="D2", seed_id="S2", required_functions=(
        s5.required_functions[0], RequiredFunction(
            "seed_storage", (EntityRef(EntityKind.INFRASTRUCTURE, "S2_storage"),),
        ),
    ))
    baseline = replace(
        baseline, network=network, permanently_failed=frozenset(),
        physical_links=frozenset(network.links + (route_d2, route_d5)),
        seeds={"S2": s2, "S5": s5}, services={task.task_id: replace(service, task=task)},
        budgets={("D2", "energy"): 2, ("D5", "energy"): 2},
        capabilities={"D2": frozenset({"relay"}), "D5": frozenset({"relay"})},
        bootstrap_permits=AuthorityPermits(frozenset({("R1", "D2"), ("R1", "D5")})),
    )
    actions = (relay, replace(relay, action_id=second_action.action_id,
                              candidate_id=second_action.action_id, provider="D2", links=(route_d2,)))
    candidates = (SeedCandidate("S2", 3, ("D2", "D5")), SeedCandidate("S5", 2, ("D2", "D5")))
    family = (
        FailureScenario("D3_destroyed", failed_uavs=frozenset({"D3"})),
        FailureScenario("D3_D2_destroyed", failed_uavs=frozenset({"D3", "D2"})),
        FailureScenario("D3_D5_destroyed", failed_uavs=frozenset({"D3", "D5"})),
        FailureScenario("S5_isolated", failed_links=frozenset({("D5", "D1")})),
        FailureScenario("R1_process_lost", failed_roles=frozenset({"R1"})),
        FailureScenario("R1_and_service_lost", failed_roles=frozenset({"R1"}),
                        failed_services=frozenset({task.task_id})),
    )
    stress = (
        FailureScenario("shared_state_loss", failed_uavs=frozenset({"D3"}),
                        unavailable_resources=frozenset({"mission_state"})),
        FailureScenario("no_authority", failed_uavs=frozenset({"D3"}),
                        revoke_bootstrap_authority=True),
    )
    return baseline, candidates, family, stress, actions


def _failure_output(failure: FailureScenario) -> dict[str, object]:
    return {name: sorted(value) if isinstance(value, frozenset) else value
            for name, value in asdict(failure).items()}


def run_placement_demo() -> dict[str, object]:
    baseline, candidates, family, stress, actions = make_placement_case()
    study = evaluate_placement(baseline, candidates, family, actions)
    expanded = evaluate_placement(baseline, candidates, family + stress, actions)
    selected = study.exact.selected
    cases = {}
    for case in expanded.scenarios:
        failed = apply_failure(baseline, case.failure)
        witness_pair = next((pair for pair in case.pairs
                             if pair.seed_id in selected and pair.actionable), None)
        restoration = None
        if witness_pair is not None:
            bootstrap = witness_pair.bootstrap
            followups = tuple(replace(action, actor=Actor(bootstrap.role_id, bootstrap.instance_id))
                              for action in actions if action.actor.role_id == bootstrap.role_id)
            pending = dict(case.required_tasks)[bootstrap.role_id]
            result = search_recovery(failed, (bootstrap, *followups), blocked_tasks=frozenset(pending))
            restoration = {"status": result.status.value, "explored_states": result.explored_states,
                           "witness": [event.action_id for event in result.witness]}
        cases[case.failure.scenario_id] = {
            "fault": _failure_output(case.failure),
            "required_tasks": case.required_tasks,
            "classification": ("no_reconstruction_required" if not case.requires_reconstruction
                               else "actionable" if case.ars(selected) else "unrecoverable"),
            "ARS_for_fixed_placement": case.ars(selected),
            "role_and_seed_state": failed.summary(),
            "host_pairs": [asdict(pair) for pair in case.pairs],
            "separate_restoration_search": restoration,
        }
    cheapest = min(candidates, key=lambda candidate: candidate.cost)
    return {
        "design_family": [failure.scenario_id for failure in family],
        "stress_cases": [failure.scenario_id for failure in stress],
        "candidates": [asdict(candidate) for candidate in candidates],
        "matrix": expanded.matrix(),
        "exact": asdict(study.exact),
        "greedy": asdict(study.greedy),
        "expanded_exact": asdict(expanded.exact),
        "expanded_greedy": asdict(expanded.greedy),
        "cheapest_single": {
            "selected": [cheapest.seed_id], "total_cost": cheapest.cost,
            "uncovered": [case.failure.scenario_id for case in study.scenarios
                          if case.requires_reconstruction and not case.alpha(cheapest.seed_id)],
        },
        "scenarios": cases,
    }
