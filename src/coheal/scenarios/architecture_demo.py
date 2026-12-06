"""Paired, synthetic recovery-plane architecture comparison.

All arms share a base state, fault objects, action evaluator and timed executor.
Placement uses design faults only.  Decision support is restricted to the
modeled report and immediate command preconditions at the fault timestamp.
"""

from dataclasses import asdict, dataclass, replace
from itertools import combinations
from math import fsum
from random import Random

from coheal.core.dependencies import EntityKind, EntityRef, RecoveryRole, RequiredFunction, observe_operational_availability, replacement_role
from coheal.core.network import InfrastructureResource
from coheal.scenarios.placement_demo import make_placement_case
from coheal.simulation.actions import ActivateStandby, Actor, Reconstruct, apply_action
from coheal.simulation.failover import DeploymentBudget, actionable_activation
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.mar import ActiveAgentOption, deploy_agents, mar_script
from coheal.simulation.delivered_observation import delivered_view, publish_local_reports
from coheal.simulation.messages import Message, MessageBus, MessageSettings
from coheal.simulation.state import ActiveInstance
from coheal.simulation.timeline import ActivationStages, Durations, MissionService, StandbyCost, TimedCommand, TimedFailure, run_timeline

POLICY_BYTES = 4096  # Synthetic common deterministic-controller image footprint.
TRAINED_ARTIFACT_BYTES = 580418  # Phase 09A selected serialized inference artifact.
HISTORY_BYTES = 0
FAILURE_TIME = 2.0
HORIZON = 10.0


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, frozenset)):
        return [_jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class Protection:
    name: str
    kind: str
    host: str
    credits: int
    policy_bytes: int
    active_energy: float
    standby_energy: float
    cpu: float
    coordination_bytes: int
    active: ActiveAgentOption | None = None


def _setup():
    base, _, _, _, relays = make_placement_case()
    task = relays[0].task_id
    network = replace(base.network, resources={**base.network.resources,
        "warm_sync": InfrastructureResource("warm_sync", "D1")})
    # R2 is operational in ordinary conditions and independently deployable.
    r2 = ActiveInstance(RecoveryRole("R2", "D1", required_communication_targets=("D3",)), "R2-original")
    base = replace(base, network=network, instances={**base.instances, "R2": r2},
                   command_owners={**base.command_owners, "R2": r2.instance_id})
    # Source D1 can deliver task status to D2/D5 after D3 fails.  The relay
    # actions require no new physical link: these routes are provisioned.
    base = replace(base, services={name: replace(service, source="D1")
                                   for name, service in base.services.items()})
    candidates = []
    for role_id, host, dependency in (("R3", "D2", "D1"), ("R4", "D5", "D2")):
        role = RecoveryRole(role_id, host, required_functions=(RequiredFunction(
            "mission_state", (EntityRef(EntityKind.UAV, dependency),)),))
        active = ActiveAgentOption(role_id, host, role, 4, POLICY_BYTES, 2, .2, 32,
                                   frozenset({"relay"}))
        candidates.append(Protection(role_id, "active", host, 4, POLICY_BYTES, 2, 0, .2, 32, active))
    for seed_id, host in (("S2", "D2"), ("S5", "D5")):
        candidates.append(Protection(seed_id, "seed", host, 2 if seed_id == "S5" else 3,
                                     POLICY_BYTES, 0, .5, .01, 0))
    for standby_id, host in (("W2", "D2"), ("W5", "D5")):
        candidates.append(Protection(standby_id, "standby", host, 4, POLICY_BYTES, 0, 2, .05, 32))
    for cold_id, host in (("C2", "D2"), ("C5", "D5")):
        candidates.append(Protection(cold_id, "cold", host, 3 if host == "D2" else 2,
                                     POLICY_BYTES, 0, .5, .01, 0))
    services = (MissionService("relay", task, weight=3),
                MissionService("state_storage", required_resources=("mission_state",), weight=1))
    actions = tuple(replace(action, actor=Actor(role, role + "-original"), links=(),
                            action_id=action.action_id + "_" + role)
                    for role in ("R1", "R2", "R3", "R4") for action in relays)
    design = (
        FailureScenario("relay_isolates_roles", failed_uavs=frozenset({"D3"})),
        FailureScenario("R1_process_loss", failed_roles=frozenset({"R1"}),
                        failed_services=frozenset({task})),
        FailureScenario("R1_host_loss", failed_uavs=frozenset({"D4"}),
                        failed_services=frozenset({task})),
        FailureScenario("D3_D5_loss", failed_uavs=frozenset({"D3", "D5"})),
    )
    held = (
        FailureScenario("D3_D2_loss", failed_uavs=frozenset({"D3", "D2"})),
        FailureScenario("shared_state_loss", failed_uavs=frozenset({"D3"}),
                        unavailable_resources=frozenset({"mission_state"})),
        FailureScenario("partition_ambiguous", failed_uavs=frozenset({"D3"}),
                        failed_links=frozenset({("D5", "D1")})),
        FailureScenario("limited_energy", failed_uavs=frozenset({"D3"})),
        FailureScenario("seed_and_host_loss", failed_uavs=frozenset({"D3", "D5"})),
        FailureScenario("structurally_unrecoverable", failed_uavs=frozenset({"D1", "D2", "D3", "D5"})),
        FailureScenario("multi_parallel", failed_uavs=frozenset({"D3"})),
        FailureScenario("multi_shared_prerequisite", failed_uavs=frozenset({"D3"}),
                        unavailable_resources=frozenset({"mission_state"})),
        FailureScenario("multi_energy_contention", failed_uavs=frozenset({"D3"})),
        FailureScenario("multi_correlated_agents", failed_uavs=frozenset({"D3", "D2"}),
                        failed_roles=frozenset({"R1", "R2"})),
    )
    return base, tuple(candidates), actions, services, design, held


def _provision(base, selected):
    active = tuple(item.active for item in selected if item.kind == "active")
    state = deploy_agents(base, active)
    # Pre-fault responsibility grants only commissioned active roles.
    state = replace(state, services={task: replace(service, task=replace(
        service.task, responsible_role_ids=service.task.responsible_role_ids | frozenset(state.instances)))
        for task, service in state.services.items()})
    seeds = {item.name: state.seeds[item.name] for item in selected if item.kind == "seed"}
    role = state.instances["R1"].role
    sync = RequiredFunction("warm_synchronization", (EntityRef(EntityKind.INFRASTRUCTURE, "warm_sync"),))
    standbys = {item.name: ActiveInstance(replace(role.on_host(item.host),
                required_communication_targets=(role.required_communication_targets
                                                if item.kind == "standby" else ()),
                required_functions=((*role.required_functions, sync) if item.kind == "standby" else
                    state.seeds["S2" if item.host == "D2" else "S5"].required_functions)), item.name)
                for item in selected if item.kind in ("standby", "cold")}
    return replace(state, seeds=seeds, standbys=standbys)


def _case(base, selected, fault, actions, services):
    initial = _provision(base, selected)
    if fault.scenario_id.startswith("multi_"):
        original = next(iter(initial.services.values()))
        cloned = {}
        extras = []
        for number in range(2, 4 if fault.scenario_id == "multi_parallel" else 3):
            task_id = f"recovery_task_{number}"
            candidate_actions = tuple(replace(candidate,
                critical_task_id=task_id, action_id=f"{candidate.action_id}_task{number}",
                required_capabilities=(("relay" if number == 2 else "relay"),))
                for candidate in original.task.candidate_actions)
            new_task = replace(original.task, task_id=task_id, candidate_actions=candidate_actions)
            cloned[task_id] = replace(original, task=new_task)
            extras.extend(replace(action, task_id=task_id,
                candidate_id=f"{action.candidate_id}_task{number}",
                action_id=f"{action.action_id}_task{number}") for action in actions)
        initial = replace(initial, services={**initial.services, **cloned})
        actions = (*actions, *extras)
        services = (*services, *(MissionService(task_id, task_id, weight=1)
                                 for task_id in cloned))
    if fault.scenario_id in ("limited_energy", "multi_energy_contention"):
        initial = replace(initial, budgets={**initial.budgets, ("D2", "energy"): 0,
                                            ("D5", "energy"): 1})
    failed = apply_failure(initial, fault)
    durations = Durations()
    bus = MessageBus(MessageSettings(delay=.5, max_age=2))
    for sequence, (role, instance) in enumerate(sorted(failed.instances.items()), 1):
        status = observe_operational_availability(instance.role.host, instance.role, failed.network)
        if status is not None:
            bus.send(Message(instance.role.host, "D1", "heartbeat", status,
                             FAILURE_TIME, sequence, 8), link_available=True)
    bus.advance(FAILURE_TIME + 1, reachable=failed.network.reachable)
    publish_local_reports(failed, bus, FAILURE_TIME)
    bus.advance(FAILURE_TIME + 1, reachable=failed.network.reachable)
    views = {role: delivered_view(initial, role, bus, FAILURE_TIME + 1)
             for role in failed.instances}
    report = {role: bus.observe("D1", instance.role.host, "heartbeat", FAILURE_TIME + 1)
              for role, instance in failed.instances.items()}
    # Same immediate rule for all arms: active role first; otherwise attempt
    # replacement of a missing original role through existing mechanisms.
    active_script = mar_script(initial, actions, start=FAILURE_TIME + 1,
                               durations=durations, delivered_views=views,
                               parallel=fault.scenario_id.startswith("multi_"))
    eligible_hosts = ("D2", "D5")
    activations = tuple(Reconstruct("rebuild_" + item.name + "_R1_" + host, item.name, "R1",
                                    host, "replacement_" + item.name + "_" + host, 1)
                        for item in selected if item.kind == "seed" for host in eligible_hosts) + tuple(
                        ActivateStandby("activate_" + item.name, "R1", item.name)
                        for item in selected if item.kind == "standby")
    original_actions = tuple(action for action in actions if action.actor.role_id == "R1")
    activations += tuple(ActivateStandby("activate_" + item.name + "_" + host,
                         "R1", item.name, cold=True, host=host)
                         for item in selected if item.kind == "cold" for host in eligible_hosts)
    suspicion = {"time": FAILURE_TIME + 1, "observer": "D1", "reports": report,
                 "suspected_roles": sorted(role for role, status in report.items() if status is not True),
                 "proves_failure": False}
    # Fixed action catalog from pre-fault configuration. No prospective action
    # is tested against the actual post-fault state when selecting commands.
    replacement_script = ()
    if report.get("R1") is not True and activations:
        start = FAILURE_TIME + 1
        for activation in activations:
            host = activation.host if isinstance(activation, Reconstruct) else (
                activation.host or initial.standbys[activation.standby_id].role.host)
            if not initial.bootstrap_permits.permits("R1", host):
                continue
            replacement_script += (TimedCommand(start, activation, 32, 8),)
            source = (initial.seeds[activation.seed_id].host if isinstance(activation, Reconstruct)
                      else initial.standbys[activation.standby_id].role.host)
            plan = ActivationStages(source, host, POLICY_BYTES, POLICY_BYTES)
            start += plan.first_action_time
    script = active_script or replacement_script
    # This is an action-selection result, separate from technical recoverability.
    actionable = bool(active_script) or any(
        actionable_activation(failed, action, original_actions) for action in activations)
    standby = StandbyCost(sum(item.policy_bytes for item in selected if item.kind != "active"),
                          HISTORY_BYTES * sum(item.kind == "seed" for item in selected),
                          sum(item.standby_energy for item in selected))
    activation_plans = {}
    for command in script:
        activation = command.action
        if isinstance(activation, (Reconstruct, ActivateStandby)):
            source = (initial.seeds[activation.seed_id].host if isinstance(activation, Reconstruct)
                      else initial.standbys[activation.standby_id].role.host)
            target = (activation.host if isinstance(activation, Reconstruct)
                      else activation.host or source)
            activation_plans[activation.action_id] = ActivationStages(
                source, target, POLICY_BYTES, POLICY_BYTES)
    def activation_report(state, time, activation):
        publish_local_reports(state, bus, time)

    def first_decision(state, time, activation):
        bus.advance(time, reachable=state.network.reachable)
        host = (activation.host if isinstance(activation, Reconstruct)
                else activation.host or initial.standbys[activation.standby_id].role.host)
        instance_id = (activation.instance_id if isinstance(activation, Reconstruct)
                       else activation.standby_id)
        policy_instance = ActiveInstance(replacement_role(initial.instances["R1"].role, host, initial.network), instance_id)
        policy_config = replace(initial, instances={**initial.instances, "R1": policy_instance},
                                command_owners={**initial.command_owners, "R1": instance_id})
        view = delivered_view(policy_config, "R1", bus, time, host_override=host)
        return mar_script(policy_config, original_actions, start=time,
                          durations=durations, delivered_views={"R1": view})
    timeline = run_timeline(initial, services, script, (TimedFailure(FAILURE_TIME, fault),),
                            failure_time=FAILURE_TIME, horizon=HORIZON,
                            critical_actions=actions, standby=standby,
                            lock_shared_resources=True, skip_redundant_activation=True,
                            activation_stages=activation_plans,
                            on_activation_complete=activation_report,
                            on_first_decision=first_decision)
    conflicts = sum(event.kind == "action_start_rejected" and
                    any(blocker.code == "role_busy" for blocker in event.blockers)
                    for event in timeline.events)
    invalidated = sum(bool(event.kind in ("action_interrupted", "action_start_rejected")
                           or event.blockers) for event in timeline.events)
    return {"fault": _jsonable(asdict(fault)), "reports": report, "suspicion": suspicion,
            "delivered_observations": {role: {"reporters": sorted(view.reporters),
                "task_status": view.task_status, "operational": view.operational}
                for role, view in views.items()},
            "message_bytes": bus.sent_bytes, "delivered_message_bytes": bus.delivered_bytes,
            "actionable": actionable, "selected_actions": [event.subject for event in timeline.events
                                             if event.kind == "action_start"],
            "mission_restored": timeline.time_to_full_mission is not None,
            "mission_loss": timeline.cumulative_mission_loss,
            "recovery_time": timeline.time_to_full_mission,
            "capped_delay": timeline.time_to_full_mission if timeline.time_to_full_mission is not None else HORIZON,
            "unresolved_tasks": [task for task in failed.services if not any(
                service.communication_task == task and timeline.services_available_at_horizon[service.name]
                for service in services)],
            "recovered_tasks": sum(service.communication_task is not None and
                                  timeline.services_available_at_horizon[service.name]
                                  for service in services),
            "recovery_makespan": max((event.time - FAILURE_TIME for event in timeline.events
                                      if event.kind == "service_restored"), default=None),
            "runtime": asdict(timeline.runtime), "conflicts": conflicts,
            "invalidated_actions": invalidated,
            "bootstrap_time": sum(activation_plans[item.action.action_id].completion
                                  if item.action.action_id in activation_plans else durations.for_action(item.action)
                                  for item in script
                                  if isinstance(item.action, (Reconstruct, ActivateStandby))),
            "events": [asdict(event) for event in timeline.events]}


def _cost(selected):
    return {"policy_storage_bytes": sum(item.policy_bytes for item in selected),
            "recurrent_history_bytes": HISTORY_BYTES * sum(item.kind == "seed" for item in selected),
            "cpu_utilization": sum(item.cpu for item in selected),
            "active_energy_per_horizon": sum(item.active_energy for item in selected),
            "standby_energy_per_horizon": sum(item.standby_energy for item in selected),
            "coordination_bytes_per_horizon": sum(item.coordination_bytes for item in selected),
            "deployment_credits": sum(item.credits for item in selected),
            "additional_physical_hosts": 0}


def _feasible(group, budget):
    cost = _cost(group)
    return (cost["deployment_credits"] <= budget.placement
            and cost["policy_storage_bytes"] <= budget.storage_bytes
            and cost["active_energy_per_horizon"] + cost["standby_energy_per_horizon"] <= budget.standby_energy
            and len({item.host for item in group}) == len(group))


def run_architecture_comparison(*, random_seed=7, budgets=None):
    base, options, actions, services, design, held = _setup()
    budgets = budgets or (DeploymentBudget(3, POLICY_BYTES, 1),
                          DeploymentBudget(5, POLICY_BYTES, 3),
                          DeploymentBudget(8, POLICY_BYTES * 2, 5))
    if any(x.placement < 0 or x.storage_bytes < 0 or x.standby_energy < 0 for x in budgets):
        raise ValueError("Budgets must be nonnegative")
    families = {"TWO_ACTIVE": ((), 0), "MAR_THREE_RANDOM": (("active",), 1),
                "MAR_THREE_OPTIMIZED": (("active",), 1), "MAR_FOUR": (("active", "active"), 2),
                "WARM_STANDBY": (("standby",), 1), "COLD_STANDBY": (("cold",), 1),
                "DISTRIBUTED_COLD": (("cold", "cold"), 2),
                "RANDOM_SEEDS": (("seed",), 1),
                "OPTIMIZED_SEEDS": (("seed",), 1), "DISTRIBUTED_SEEDS": (("seed", "seed"), 2),
                "HYBRID": (("active", "seed"), 2)}
    output = []
    for budget in budgets:
        architectures = {}
        for name, (kinds, count) in families.items():
            candidates = [group for group in combinations(options, count)
                          if tuple(sorted(item.kind for item in group)) == tuple(sorted(kinds))
                          and _feasible(group, budget)]
            if name.endswith("RANDOM") or name == "RANDOM_SEEDS":
                selected = Random(random_seed).choice(candidates) if candidates else None
            else:
                selected = min(candidates, key=lambda group: (
                    -sum(_case(base, group, fault, actions, services)["actionable"] for fault in design),
                    sum(_case(base, group, fault, actions, services)["mission_loss"] for fault in design),
                    _cost(group)["deployment_credits"], tuple(item.name for item in group))) if candidates else None
            if selected is None:
                architectures[name] = {"feasible": False, "placement": [], "cases": {},
                                       "nearest_feasible": min(((_cost(group), [item.name for item in group])
                                                                for group in combinations(options, count)
                                                                if tuple(sorted(item.kind for item in group)) == tuple(sorted(kinds))),
                                                               key=lambda row: row[0]["deployment_credits"], default=None)}
                continue
            cases = {fault.scenario_id: _case(base, selected, fault, actions, services)
                     for fault in (*design, *held)}
            architectures[name] = {"feasible": True, "placement": [item.name for item in selected],
                                   "active_roles": 2 + sum(item.kind == "active" for item in selected),
                                   "cost": _cost(selected), "cases": cases,
                                   "design_coverage": [fault.scenario_id for fault in design if cases[fault.scenario_id]["actionable"]],
                                   "held_out_coverage": [fault.scenario_id for fault in held if cases[fault.scenario_id]["actionable"]],
                                   "mission_loss_sum": fsum(row["mission_loss"] for row in cases.values())}
        output.append({"budget": asdict(budget), "architectures": architectures})
    # Pareto dominance uses every provisioning dimension and both outcomes;
    # no conversion between bytes, credits, energy, CPU or mission seconds.
    for budget_row in output:
        arms = budget_row["architectures"]
        for name, arm in arms.items():
            if not arm["feasible"]:
                continue
            own = arm["cost"]
            arm["pareto_dominated_by"] = [other_name for other_name, other in arms.items()
                if other_name != name and other["feasible"] and
                all(other["cost"][key] <= own[key] for key in own) and
                other["mission_loss_sum"] <= arm["mission_loss_sum"] and
                len(other["held_out_coverage"]) >= len(arm["held_out_coverage"]) and
                (other["cost"] != own or other["mission_loss_sum"] < arm["mission_loss_sum"]
                 or len(other["held_out_coverage"]) > len(arm["held_out_coverage"]))]
    fault_ids = [fault.scenario_id for fault in (*design, *held)]
    distributions = {
        "equal_named_fault_weights": {fault: 1 / len(fault_ids) for fault in fault_ids},
        "relay_fault_weighted": {fault: (3 if fault == "relay_isolates_roles" else 1) / (len(fault_ids) + 2)
                                 for fault in fault_ids},
    }
    for budget_row in output:
        for arm in budget_row["architectures"].values():
            if arm["feasible"]:
                arm["assumed_weighted_loss"] = {
                    name: fsum(weight * arm["cases"][fault]["mission_loss"]
                               for fault, weight in weights.items())
                    for name, weights in distributions.items()}
    return {"label": "PAIRED SYNTHETIC ARCHITECTURE VALIDATION",
            "policy_bytes": POLICY_BYTES, "trained_artifact_bytes": TRAINED_ARTIFACT_BYTES,
            "failure_time": FAILURE_TIME, "horizon": HORIZON,
            "design": [_jsonable(asdict(fault)) for fault in design],
            "held_out": [_jsonable(asdict(fault)) for fault in held],
            "budgets": output, "assumed_failure_distributions": distributions,
            "assumptions": {"credits": "synthetic deployment credits",
                            "energy": "synthetic units per ten-second post-fault horizon",
                            "cpu": "fraction of one normalized processor per provisioned controller",
                            "policy_storage": "4,096 bytes assumed per deterministic-controller image; actual trained QMIX reconstruction is evaluated separately",
                            "failure_probabilities": "none assumed; each named fault counted equally in summaries"}}
