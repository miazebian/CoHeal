"""Frozen multi-agent redundancy deployments in the offline recovery simulator."""

from dataclasses import asdict, dataclass, replace
from random import Random

from coheal.core.dependencies import RecoveryRole, operationally_available
from coheal.simulation.actions import Actor, AssignRelay, ReassignTask, apply_action
from coheal.simulation.failover import DeploymentBudget
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.state import ActiveInstance, SimulationState
from coheal.simulation.timeline import Durations, MissionService, TimedCommand, TimedFailure, run_timeline
from coheal.learning.observation import LocalView, available, local_view


@dataclass(frozen=True)
class ActiveAgentOption:
    role_id: str
    host: str
    role: RecoveryRole
    placement_cost: int
    policy_bytes: int
    active_energy: float
    cpu_utilization: float
    coordination_bytes: int
    capabilities: frozenset[str]

    def __post_init__(self):
        if (self.role.role_id != self.role_id or self.role.host != self.host
                or self.placement_cost < 0 or self.policy_bytes < 0
                or self.active_energy < 0 or not 0 <= self.cpu_utilization <= 1
                or self.coordination_bytes < 0):
            raise ValueError("Invalid active-agent deployment option")


def place_agents(options: tuple[ActiveAgentOption, ...], count: int,
                 budget: DeploymentBudget, coverage: dict[str, set[str]],
                 *, random_seed: int | None = None) -> tuple[ActiveAgentOption, ...]:
    """Select before faults; optimize design coverage or draw a seeded feasible placement."""
    from itertools import combinations
    if count < 0 or len({option.role_id for option in options}) != len(options):
        raise ValueError("Invalid role count or duplicate role")
    feasible = [group for group in combinations(sorted(options, key=lambda x: x.role_id), count)
                if sum(x.placement_cost for x in group) <= budget.placement
                and sum(x.policy_bytes for x in group) <= budget.storage_bytes
                and sum(x.active_energy for x in group) <= budget.standby_energy]
    if not feasible:
        return ()
    if random_seed is not None:
        return Random(random_seed).choice(feasible)
    return min(feasible, key=lambda group: (-len(set().union(*(coverage[x.role_id] for x in group))),
                                            sum(x.placement_cost for x in group),
                                            tuple(x.role_id for x in group)))


def deploy_agents(state: SimulationState, options: tuple[ActiveAgentOption, ...]) -> SimulationState:
    if len({option.host for option in options}) != len(options):
        raise ValueError("Active agents require distinct provisioned hosts in this scenario")
    instances, owners, capabilities = dict(state.instances), dict(state.command_owners), dict(state.capabilities)
    for option in options:
        if option.role_id in instances or not state.network.nodes[option.host].can_host_recovery:
            raise ValueError("Duplicate role or unavailable hosting capability")
        instances[option.role_id] = ActiveInstance(option.role, option.role_id + "-original")
        owners[option.role_id] = option.role_id + "-original"
        capabilities[option.host] = capabilities.get(option.host, frozenset()) | option.capabilities
    return replace(state, instances=instances, command_owners=owners, capabilities=capabilities)


def mar_script(state: SimulationState, actions: tuple[AssignRelay, ...],
               *, start: float, durations: Durations = Durations(),
               local_evidence: bool = False, parallel: bool = False,
               delivered_views: dict[str, LocalView] | None = None) -> tuple[TimedCommand, ...]:
    """One deterministic immediate-feasibility rule for every architecture.

    A reachable incumbent delegates to an authorized extra role if needed.
    Otherwise an already assigned authorized role executes directly.  No oracle
    searches future states; the same current snapshot is used for each option.
    """
    commands = []
    current = state
    now = start
    role_free: dict[str, float] = {}
    provider_free: dict[str, float] = {}
    for task_id in sorted({action.task_id for action in actions}):
        if not local_evidence and delivered_views is None and current.service_up(task_id):
            continue
        service = current.services[task_id]
        choices = sorted((action for action in actions if action.task_id == task_id),
                         key=lambda action: (
                             max(role_free.get(action.actor.role_id, start),
                                 provider_free.get(action.provider, start)) if parallel else start,
                             action.actor.role_id not in service.task.responsible_role_ids,
                             action.actor.role_id, action.action_id))
        for template in choices:
            role_id = template.actor.role_id
            instance = current.instances.get(role_id)
            if instance is None:
                continue
            relay = replace(template, actor=Actor(role_id, instance.instance_id))
            if role_id not in service.task.responsible_role_ids:
                evidence_state = delivered_views[role_id].projected if delivered_views is not None else current
                evidence_service = evidence_state.services[task_id]
                issuer = next((evidence_state.instances[name]
                               for name in sorted(evidence_service.task.responsible_role_ids)
                               if name in evidence_state.instances
                               and operationally_available(evidence_state.instances[name].role,
                                                           evidence_state.network)
                               and evidence_state.command_owners.get(name) == evidence_state.instances[name].instance_id
                               and evidence_state.network.reachable(
                                   evidence_state.instances[name].role.host, instance.role.host)), None)
                if issuer is None:
                    continue
                transfer = ReassignTask("delegate_" + task_id + "_" + role_id,
                                        Actor(issuer.role.role_id, issuer.instance_id), task_id, role_id)
                result = apply_action(evidence_state, transfer)
                if not result.success:
                    continue
                candidate = result.state
                if not apply_action(candidate, relay).success:
                    continue
                commands.append(TimedCommand(now, transfer, 16))
                now += durations.for_action(transfer)
                current = candidate
            elif not (available(delivered_views[role_id], role_id, relay) if delivered_views is not None
                      else available(local_view(current, role_id), role_id, relay) if local_evidence
                      else apply_action(current, relay).success):
                continue
            scheduled = max(start, role_free.get(role_id, start), provider_free.get(relay.provider, start)) if parallel else now
            commands.append(TimedCommand(scheduled, relay, 32))
            if parallel:
                role_free[role_id] = provider_free[relay.provider] = scheduled + durations.for_action(relay)
            else:
                now += durations.for_action(relay)
            if not local_evidence and delivered_views is None:
                current = apply_action(current, relay).state
            break
    return tuple(commands)


def evaluate_mar_case(initial: SimulationState, failure: FailureScenario,
                      actions: tuple[AssignRelay, ...], services: tuple[MissionService, ...],
                      *, options: tuple[ActiveAgentOption, ...] = (),
                      failure_time: float = 2, horizon: float = 10) -> dict:
    deployed = deploy_agents(initial, options)
    # Explicit pre-fault shared responsibility is a modeled authorization,
    # independent of the exclusive command-owner token for each role.
    services_with_grants = {task_id: replace(service, task=replace(
        service.task, responsible_role_ids=service.task.responsible_role_ids | frozenset(deployed.instances)))
        for task_id, service in deployed.services.items()}
    deployed = replace(deployed, services=services_with_grants)
    failed = apply_failure(deployed, failure)
    script = mar_script(failed, actions, start=failure_time + 1)
    timeline = run_timeline(deployed, services, script, (TimedFailure(failure_time, failure),),
                            failure_time=failure_time, horizon=horizon, critical_actions=actions)
    return {"failure": failure.scenario_id, "actionable_recovery": bool(script),
            "selected_actions": [command.action.action_id for command in script],
            "mission_restored": timeline.time_to_full_mission is not None,
            "mission_loss": timeline.cumulative_mission_loss,
            "recovery_time": timeline.time_to_full_mission,
            "unresolved_critical_tasks": [task_id for task_id in failed.services
                                          if not timeline.services_available_at_horizon.get(task_id, False)],
            "command_conflicts": sum(event.kind == "action_start_rejected" and
                                     any(item.code == "role_busy" for item in event.blockers)
                                     for event in timeline.events),
            "runtime": asdict(timeline.runtime), "events": [asdict(event) for event in timeline.events]}
