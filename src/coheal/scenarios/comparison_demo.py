"""Reproducible, paired five-UAV failover comparison with synthetic inputs."""

from dataclasses import asdict, replace
from math import isfinite

from coheal.core.dependencies import EntityKind, EntityRef, RequiredFunction
from coheal.core.network import InfrastructureResource
from coheal.placement.survivability import SeedCandidate, evaluate_placement, evaluate_scenarios
from coheal.scenarios.placement_demo import _failure_output, make_placement_case
from coheal.simulation.actions import ActivateStandby, Reconstruct, apply_action
from coheal.simulation.failover import (
    DeploymentBudget, DeploymentOption, actionable_activation, recovery_script, select_deployment,
)
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.state import ActiveInstance
from coheal.simulation.timeline import Durations, MissionService, StandbyCost, TimedFailure, run_timeline


def run_comparison(*, random_seed: int = 7, suspicion_delay: float = 1) -> dict[str, object]:
    if not isfinite(suspicion_delay) or suspicion_delay < 0:
        raise ValueError("Suspicion delay must be finite and nonnegative")
    baseline, seed_candidates, design, stress, relays = make_placement_case()
    task = relays[0].task_id
    ordinary = FailureScenario("relay_configuration_lost", failed_services=frozenset({task}))
    design += (ordinary,)
    held_out = stress + (
        FailureScenario("R1_host_destroyed", failed_uavs=frozenset({"D4"})),
        FailureScenario("warm_sync_loss", failed_uavs=frozenset({"D3"}),
                        unavailable_resources=frozenset({"warm_sync"})),
        FailureScenario("D5_partition", failed_uavs=frozenset({"D3"}),
                        failed_links=frozenset({("D5", "D1")})),
        FailureScenario("beyond_capacity", failed_uavs=frozenset({"D1", "D2", "D3", "D5"})),
        FailureScenario("partition_no_authority", failed_uavs=frozenset({"D3"}),
                        failed_links=frozenset({("D2", "D1")}), revoke_bootstrap_authority=True),
    )
    s1 = replace(baseline.seeds["S5"], host="D1", seed_id="S1")
    baseline = replace(baseline, seeds={**baseline.seeds, "S1": s1},
                       network=replace(baseline.network, resources={
                           **baseline.network.resources,
                           "warm_sync": InfrastructureResource("warm_sync", "D1"),
                       }))
    seed_candidates += (SeedCandidate("S1", 4, ("D2", "D5")),)
    seed_options = tuple(DeploymentOption(item.seed_id, int(item.cost), StandbyCost(1024, 256, .5))
                         for item in seed_candidates)
    warm_options = tuple(DeploymentOption(f"W{host[-1]}", 4, StandbyCost(3000, 512, 2), 512)
                         for host in ("D2", "D5"))
    role = baseline.instances["R1"].role
    sync = RequiredFunction("warm_synchronization", (EntityRef(EntityKind.INFRASTRUCTURE, "warm_sync"),))
    standby_catalog = {item.name: ActiveInstance(
        replace(role.on_host(f"D{item.name[-1]}"), required_functions=(*role.required_functions, sync)),
        item.name,
    ) for item in warm_options}
    all_faults = (*design, *held_out)
    design_study = evaluate_placement(baseline, seed_candidates, design, relays)
    design_reports = {case.failure.scenario_id: case for case in design_study.scenarios}
    seed_coverage = {seed: {fault for fault, indicator in row.items() if indicator}
                     for seed, row in design_study.matrix().items()}
    snapshots = {fault.scenario_id: apply_failure(baseline, fault) for fault in all_faults}
    warm_coverage = {option.name: {
        fault.scenario_id for fault in design
        if design_reports[fault.scenario_id].requires_reconstruction and actionable_activation(
            replace(snapshots[fault.scenario_id], standbys={option.name: standby_catalog[option.name]}),
            ActivateStandby(f"activate_{option.name}", "R1", option.name), relays,
        )
    } for option in warm_options}
    services = (MissionService("relay", task, weight=3),
                MissionService("state_storage", required_resources=("mission_state",), weight=1))
    durations = Durations()
    failure_time, horizon = 2, 10

    def evaluate(options, architecture):
        names = tuple(item.name for item in options)
        seeds = {name: baseline.seeds[name] for name in names if name in baseline.seeds}
        standbys = {name: standby_catalog[name] for name in names if name in standby_catalog}
        initial = replace(baseline, seeds=seeds, standbys=standbys)
        deployment_cost = sum(item.placement_cost for item in options)
        standby = StandbyCost(sum(item.standby.software_bytes for item in options),
                              sum(item.standby.state_bytes for item in options),
                              sum(item.standby.energy for item in options))
        activations = tuple(
            Reconstruct(f"rebuild_{item.seed_id}_{host}", item.seed_id, "R1", host,
                        f"replacement_{item.seed_id}_{host}", item.bootstrap_energy)
            for item in seed_candidates if item.seed_id in seeds
            for host in sorted(item.hosts, key=lambda host: (host != seeds[item.seed_id].host, host))
        ) + tuple(ActivateStandby(f"activate_{name}", "R1", name) for name in standbys)
        cases = {}
        for fault in all_faults:
            fault_id = fault.scenario_id
            failed = replace(snapshots[fault_id], seeds=seeds, standbys=standbys)
            script, observation = recovery_script(
                failed, activations, relays, failure_time, suspicion_delay, durations, "D1",
            )
            required = reports[fault_id].requires_reconstruction
            reachable = (any(actionable_activation(failed, action, relays)
                             for action in activations) if required else None)
            readiness = []
            for action in activations:
                result = apply_action(failed, action)
                readiness.append({"activation": action.action_id, "permitted_and_ready": result.success,
                                  "blockers": [asdict(item) for item in result.event.blockers]})
            timeline = run_timeline(
                initial, services, script, (TimedFailure(failure_time, fault),),
                failure_time=failure_time, horizon=horizon, critical_actions=relays,
                durations=durations, standby=standby,
            )
            successes = [event.kind for event in timeline.events
                         if event.kind in ("standby_failover", "reconstruction")]
            cases[fault_id] = {
                "coverage_required": required, "actionable_replacement_coverage": reachable,
                "seed_ars": reports[fault_id].ars(tuple(seeds)) if required and seeds else None,
                "suspicion": observation, "activation_checks": readiness,
                "activation_successes": successes, "timeline": asdict(timeline),
                "unresolved_events": [asdict(event) for event in timeline.events
                                      if event.blockers or event.kind == "action_unfinished"],
            }
        return {
            "architecture": architecture, "selected": names, "placement_cost": deployment_cost,
            "standby": asdict(standby),
            "standby_synchronization_bytes": sum(item.synchronization_bytes for item in options),
            "total_mission_loss": sum(case["timeline"]["cumulative_mission_loss"] for case in cases.values()),
            "uncovered": [fault for fault, case in cases.items()
                          if case["actionable_replacement_coverage"] is False],
            "coverage_by_family": {
                family: {
                    "covered": [fault.scenario_id for fault in faults
                                if cases[fault.scenario_id]["actionable_replacement_coverage"] is True],
                    "uncovered": [fault.scenario_id for fault in faults
                                  if cases[fault.scenario_id]["actionable_replacement_coverage"] is False],
                    "not_required": [fault.scenario_id for fault in faults
                                     if not cases[fault.scenario_id]["coverage_required"]],
                }
                for family, faults in (("design", design), ("held_out", held_out))
            },
            "cases": cases,
        }

    def planning(credits):
        budget = DeploymentBudget(credits, credits * 1024, credits)
        return budget, {
            "NO_BACKUP": (),
            "CONVENTIONAL_WARM_STANDBY": select_deployment(warm_options, budget, warm_coverage, max_count=1),
            "RANDOM_SEEDS": select_deployment(seed_options, budget, seed_coverage, random_seed=random_seed),
            "COHEAL_OPTIMIZED": select_deployment(seed_options, budget, seed_coverage),
            "COST_MATCHED_STANDBY": select_deployment(warm_options, budget, warm_coverage),
        }

    budget, plans = planning(5)
    sensitivity_plans = {credits: planning(credits) for credits in (3, 5, 8)}
    held_reports = evaluate_scenarios(baseline, seed_candidates, held_out, relays)
    reports = {**design_reports, **{case.failure.scenario_id: case for case in held_reports}}
    comparisons = {name: evaluate(plan, name) for name, plan in plans.items()}
    sensitivity = []
    for credits in (3, 5, 8):
        limit, allocations = sensitivity_plans[credits]
        for name in ("RANDOM_SEEDS", "COHEAL_OPTIMIZED", "COST_MATCHED_STANDBY"):
            result = comparisons[name] if credits == 5 else evaluate(allocations[name], name)
            sensitivity.append({"budget": asdict(limit), **{
                key: result[key] for key in ("architecture", "selected", "placement_cost",
                                             "total_mission_loss", "uncovered")
            }})
    return {
        "label": "SYNTHETIC VALIDATION DATA",
        "random_seed": random_seed, "suspicion_delay_seconds": suspicion_delay,
        "budget": asdict(budget), "durations_seconds": asdict(durations),
        "design": [_failure_output(fault) for fault in design],
        "held_out": [_failure_output(fault) for fault in held_out],
        "seed_design_matrix": design_study.matrix(),
        "deployment_options": [asdict(option) for option in (*seed_options, *warm_options)],
        "architectures": comparisons, "sensitivity": sensitivity,
    }
