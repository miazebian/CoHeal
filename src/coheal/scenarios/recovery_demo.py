"""Executable five-UAV recovery cases for the offline diagnostic."""

from dataclasses import asdict, replace

from coheal.core.dependencies import RecoveryRole
from coheal.core.network import Link
from coheal.reconstruction.authority import AuthorityPermits
from coheal.scenarios.five_uav import make_five_uav_scenario
from coheal.simulation.actions import (
    ActivateRoute, Actor, AssignRelay, Noop, Reconstruct, SimulationAction, apply_action,
)
from coheal.simulation.search import search_recovery
from coheal.simulation.state import ActiveInstance, CriticalService, SimulationState


def make_recovery_case() -> tuple[SimulationState, Reconstruct, AssignRelay, Link]:
    scenario = make_five_uav_scenario()
    route = Link("D4", "D5")
    task = scenario.relay_recovery_task
    task = replace(task, candidate_actions=(
        replace(task.candidate_actions[0], action_id="configure_D5_relay", command_target="D5"),
    ))
    state = SimulationState(
        network=scenario.network.fail("D3"),
        physical_links=frozenset(scenario.network.links + (route,)),
        permanently_failed=frozenset({"D3"}),
        instances={"R1": ActiveInstance(scenario.role, "R1-original")},
        seeds={"S5": scenario.seed},
        services={task.task_id: CriticalService(task, "D4", "D1", "D3")},
        command_owners={"R1": "R1-original"},
        bootstrap_permits=AuthorityPermits(frozenset({("R1", "D5")})),
        capabilities={"D5": frozenset({"relay"})},
        budgets={("D5", "energy"): 2},
    )
    reconstruct = Reconstruct("reconstruct_R1_on_D5", "S5", "R1", "D5", "R1-replacement")
    configure = AssignRelay(
        "configure_D5_relay", Actor("R1", "R1-replacement"), task.task_id,
        task.candidate_actions[0].action_id, "D5", (route,),
    )
    return state, reconstruct, configure, route


def _case(
    state: SimulationState,
    actions: tuple[SimulationAction, ...],
    *,
    attempts: tuple[SimulationAction, ...] = (),
    max_depth: int = 8,
) -> dict[str, object]:
    result = search_recovery(state, actions, max_depth=max_depth)
    events = [asdict(event) for event in result.witness]
    attempted_events = []
    attempted_state = state
    for action in attempts:
        execution = apply_action(attempted_state, action)
        attempted_state = execution.state
        attempted_events.append(asdict(execution.event))
    return {
        "status": result.status.value,
        "gamma": result.gamma,
        "blocked_tasks": sorted(result.blocked_tasks),
        "restored_tasks": sorted(result.restored_tasks),
        "explored_states": result.explored_states,
        "reasons": result.reasons,
        "initial_state": state.summary(),
        "attempts": attempted_events,
        "witness": events,
        "final_state": events[-1]["resulting_state"] if events else attempted_state.summary(),
    }


def run_recovery_demo() -> dict[str, object]:
    initial, reconstruct, configure, route = make_recovery_case()
    original = Actor("R1", "R1-original")
    direct_relay = replace(configure, actor=original)
    alternate_role = ActiveInstance(RecoveryRole("R2", "D5"), "R2-original")
    alternate = replace(initial,
                        instances={**initial.instances, "R2": alternate_role},
                        command_owners={**initial.command_owners, "R2": alternate_role.instance_id},
                        bootstrap_permits=AuthorityPermits())
    enable_route = ActivateRoute("activate_alternate_path", Actor("R2", "R2-original"),
                                 "D5", (route,))
    normal = make_five_uav_scenario().network
    isolated_seed = replace(initial, network=replace(normal, links=tuple(
        link for link in normal.links if link.source != "D5"
    )), permanently_failed=frozenset())

    unreachable = replace(initial, physical_links=initial.physical_links - {route})
    return {
        "authorized_reconstruction": _case(initial, (Noop(), reconstruct, configure),
                                            attempts=(direct_relay,)),
        "missing_authority": _case(replace(initial, bootstrap_permits=AuthorityPermits()),
                                   (reconstruct, configure), attempts=(reconstruct,)),
        "alternative_without_reconstruction": _case(alternate, (enable_route, direct_relay)),
        "isolated_seed": _case(isolated_seed, (reconstruct,), attempts=(reconstruct,)),
        "unreachable": _case(unreachable, (Noop(), reconstruct, configure),
                             attempts=(reconstruct, configure)),
        "restricted_depth": _case(initial, (reconstruct, configure), max_depth=1),
    }
