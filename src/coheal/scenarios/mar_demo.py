"""Small paired synthetic MAR/Seed comparison with frozen design placements."""

from dataclasses import asdict, replace

from coheal.core.dependencies import EntityKind, EntityRef, RecoveryRole, RequiredFunction
from coheal.scenarios.placement_demo import make_placement_case
from coheal.simulation.actions import Actor
from coheal.simulation.failover import DeploymentBudget
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.mar import ActiveAgentOption, evaluate_mar_case, place_agents
from coheal.simulation.timeline import MissionService


def run_mar_demo(seed: int = 7) -> dict:
    baseline, _, _, _, relays = make_placement_case()
    task_id = relays[0].task_id
    state = replace(baseline, seeds={})
    # D2 and D5 have different hosting and command paths, but both share D1
    # mission state.  The last option has an independent D2 state dependency.
    def option(name, host, state_host, credits):
        role = RecoveryRole(name, host, required_functions=(RequiredFunction(
            "mission_state", (EntityRef(EntityKind.UAV, state_host),)),))
        return ActiveAgentOption(name, host, role, credits, 3000, 2, .2, 32,
                                 frozenset({"relay"}))
    options = (option("R3", "D2", "D1", 4), option("R4", "D5", "D2", 4))
    design = (FailureScenario("relay_down", failed_uavs=frozenset({"D3"})),
              FailureScenario("R1_lost", failed_roles=frozenset({"R1"}),
                              failed_services=frozenset({task_id})))
    held = (FailureScenario("D3_D2_down", failed_uavs=frozenset({"D3", "D2"})),
            FailureScenario("D3_D5_down", failed_uavs=frozenset({"D3", "D5"})),
            FailureScenario("shared_state_down", failed_uavs=frozenset({"D3"}),
                            unavailable_resources=frozenset({"mission_state"})))
    services = (MissionService("relay", task_id, weight=3),
                MissionService("state_storage", required_resources=("mission_state",), weight=1))
    all_actions = tuple(replace(action, actor=Actor(role, role + "-original"),
                                action_id=action.action_id + "_" + role)
                        for role in ("R1", "R2", "R3", "R4") for action in relays)
    # R2 is a genuine incumbent and can receive delegated tasks; the deployed
    # extras acquire their own roles and authority before any fault is injected.
    r2 = replace(option("R2", "D1", "D1", 0),
                 role=RecoveryRole("R2", "D1", required_communication_targets=("D3",)),
                 capabilities=frozenset())
    from coheal.simulation.mar import deploy_agents
    state = deploy_agents(state, (r2,))
    # Pre-fault authority grants all commissioned roles the right to attempt
    # recovery of the same task.  Command ownership remains instance-specific.
    # Apply each grant only once its role is deployed, preserving state validation.
    coverage = {item.role_id: {fault.scenario_id for fault in design
                               if evaluate_mar_case(state, fault, all_actions, services,
                                                    options=(item,))["mission_restored"]}
                for item in options}
    budget = DeploymentBudget(8, 6500, 4)
    choices = {
        "TWO_ACTIVE": (),
        "THREE_ACTIVE_RANDOM": place_agents(options, 1, budget, coverage, random_seed=seed),
        "THREE_ACTIVE_DEPENDENCY_AWARE": place_agents(options, 1, budget, coverage),
        "FOUR_ACTIVE": place_agents(options, 2, budget, coverage),
    }
    architectures = {}
    for name, selected in choices.items():
        results = {fault.scenario_id: evaluate_mar_case(state, fault, all_actions, services,
                                                         options=selected)
                   for fault in (*design, *held)}
        architectures[name] = {
            "active_roles": 2 + len(selected), "placement": [item.role_id for item in selected],
            "cost": {"policy_storage_bytes": sum(item.policy_bytes for item in selected),
                     "active_energy_per_horizon": sum(item.active_energy for item in selected),
                     "cpu_utilization": sum(item.cpu_utilization for item in selected),
                     "coordination_bytes_per_horizon": sum(item.coordination_bytes for item in selected),
                     "deployment_credits": sum(item.placement_cost for item in selected),
                     "standby_energy": 0, "activation_delay": 0},
            "design_coverage": [fault.scenario_id for fault in design
                                if results[fault.scenario_id]["mission_restored"]],
            "held_out_coverage": [fault.scenario_id for fault in held
                                  if results[fault.scenario_id]["mission_restored"]],
            "cases": results,
        }
    return {"label": "SYNTHETIC MAR VALIDATION; no statistical superiority claim",
            "seed": seed, "budget": asdict(budget),
            "design": [fault.scenario_id for fault in design],
            "held_out": [fault.scenario_id for fault in held],
            "options": [asdict(item) for item in options], "architectures": architectures}
