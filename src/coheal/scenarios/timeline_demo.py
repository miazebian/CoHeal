"""Matched synthetic timing validation on the five-UAV recovery topology."""

from dataclasses import asdict, replace

from coheal.core.network import Link
from coheal.reconstruction.authority import AuthorityPermits
from coheal.scenarios.five_uav import make_five_uav_scenario
from coheal.scenarios.recovery_demo import make_recovery_case
from coheal.simulation.actions import Actor
from coheal.simulation.failures import FailureScenario
from coheal.simulation.timeline import (
    Durations, MissionService, StandbyCost, TimedCommand, TimedFailure, run_timeline,
)


def run_timeline_demo() -> dict[str, object]:
    state, bootstrap, relay, route = make_recovery_case()
    network = make_five_uav_scenario().network
    baseline = replace(state, network=network, permanently_failed=frozenset())
    management = Link("D4", "D1")
    surviving = replace(
        baseline, seeds={}, bootstrap_permits=AuthorityPermits(),
        network=replace(network, links=network.links + (management,)),
        physical_links=baseline.physical_links | {management},
    )
    isolated = replace(baseline, seeds={}, bootstrap_permits=AuthorityPermits())
    original_relay = replace(relay, actor=Actor("R1", "R1-original"))
    bootstrap = replace(bootstrap, energy_cost=1)
    durations = Durations()
    failure_time = 2
    horizon = 10
    failures = (TimedFailure(failure_time, FailureScenario("D3_destroyed",
                                                          failed_uavs=frozenset({"D3"}))),)
    services = (
        MissionService("relay_communication", relay.task_id, weight=3),
        MissionService("mission_state_storage", required_resources=("mission_state",), weight=1),
    )
    configurations = (
        ("A_surviving_agent", surviving, (TimedCommand(failure_time, original_relay, 32),), StandbyCost()),
        ("B_isolated_agent", isolated, (TimedCommand(failure_time, original_relay, 32),), StandbyCost()),
        ("C_authorized_seed", baseline, (
            TimedCommand(failure_time, bootstrap, 128),
            TimedCommand(failure_time + durations.bootstrap, relay, 32),
        ), StandbyCost(1024, 256, 0.5)),
    )
    return {
        "label": "SYNTHETIC VALIDATION DATA",
        "time_unit": "seconds",
        "energy_unit": "synthetic energy units",
        "durations": asdict(durations),
        "counterfactual": "A alone has a directed D4 to D1 management link. All cases lose D3.",
        "services": [asdict(service) for service in services],
        "cases": {
            name: asdict(run_timeline(
                initial, services, script, failures,
                failure_time=failure_time, horizon=horizon, critical_actions=(relay,),
                durations=durations, standby=standby,
            ))
            for name, initial, script, standby in configurations
        },
    }
