"""Deployment mechanisms and a shared one-step recovery rule."""

from dataclasses import dataclass, replace
from itertools import combinations
from random import Random

from coheal.core.dependencies import observe_operational_availability
from coheal.simulation.actions import ActivateStandby, Actor, AssignRelay, Reconstruct, apply_action
from coheal.simulation.state import SimulationState
from coheal.simulation.timeline import Durations, StandbyCost, TimedCommand

Activation = ActivateStandby | Reconstruct


@dataclass(frozen=True)
class DeploymentOption:
    name: str
    placement_cost: int
    standby: StandbyCost
    synchronization_bytes: int = 0


@dataclass(frozen=True)
class DeploymentBudget:
    placement: int
    storage_bytes: int
    standby_energy: float

    def permits(self, options: tuple[DeploymentOption, ...]) -> bool:
        return (sum(option.placement_cost for option in options) <= self.placement
                and sum(option.standby.software_bytes + option.standby.state_bytes
                        for option in options) <= self.storage_bytes
                and sum(option.standby.energy for option in options) <= self.standby_energy)


def select_deployment(
    options: tuple[DeploymentOption, ...],
    budget: DeploymentBudget,
    coverage: dict[str, set[str]],
    *,
    max_count: int | None = None,
    random_seed: int | None = None,
) -> tuple[DeploymentOption, ...]:
    """Freeze a budget-feasible deployment before evaluating any held-out fault."""
    options = tuple(sorted(options, key=lambda option: option.name))
    if random_seed is not None:
        order = list(options)
        Random(random_seed).shuffle(order)
        selected = ()
        for option in order:
            candidate = (*selected, option)
            if budget.permits(candidate) and (max_count is None or len(candidate) <= max_count):
                selected = candidate
        return tuple(sorted(selected, key=lambda option: option.name))
    feasible = (
        group for size in range((len(options) if max_count is None else max_count) + 1)
        for group in combinations(options, size) if budget.permits(group)
    )
    return min(feasible, key=lambda group: (
        -len(set().union(*(coverage[option.name] for option in group))),
        sum(option.placement_cost for option in group),
        tuple(option.name for option in group),
    ))


def first_relay(state: SimulationState, actions: tuple[AssignRelay, ...]) -> AssignRelay | None:
    for action in sorted(actions, key=lambda item: item.action_id):
        if state.service_up(action.task_id):
            continue
        instance = state.instances[action.actor.role_id]
        command = replace(action, actor=Actor(instance.role.role_id, instance.instance_id))
        if apply_action(state, command).success:
            return command
    return None


def actionable_activation(
    state: SimulationState, activation: Activation, relays: tuple[AssignRelay, ...],
) -> bool:
    result = apply_action(state, activation)
    return result.success and first_relay(result.state, tuple(
        action for action in relays if action.actor.role_id == activation.role_id
    )) is not None


def recovery_script(
    state: SimulationState,
    activations: tuple[Activation, ...],
    relays: tuple[AssignRelay, ...],
    failure_time: float,
    suspicion_delay: float,
    durations: Durations,
    observer: str,
    delivered_reports: dict[str, bool | None] | None = None,
) -> tuple[tuple[TimedCommand, ...], dict[str, object]]:
    """Use the same one-step feasibility information for every architecture.

    The snapshot is the observation at the scheduled fault. There is no
    lookahead search or access to later failures.
    """
    pending = tuple(action for action in relays if not state.service_up(action.task_id))
    roles = {action.actor.role_id for action in pending}
    reports = ({role: observe_operational_availability(observer, state.instances[role].role, state.network)
                for role in sorted(roles)} if delivered_reports is None else
               {role: delivered_reports.get(role) for role in sorted(roles)})
    suspicion_time = failure_time + suspicion_delay
    suspect = {role for role, report in reports.items() if report is not True}
    observation = {"time": suspicion_time, "observer": observer, "reports": reports,
                   "suspected_roles": sorted(suspect), "proves_failure": False}
    relay = first_relay(state, pending)
    if relay is not None:
        return (TimedCommand(suspicion_time, relay, 32),), observation
    choices = tuple(action for action in activations if action.role_id in suspect)
    if not choices:
        return (), observation
    # Probe the same immediate preconditions for both replacement mechanisms.
    activation = next((action for action in choices if apply_action(state, action).success), choices[0])
    result = apply_action(state, activation)
    message_bytes = 128 if isinstance(activation, Reconstruct) else 32
    commands = (TimedCommand(suspicion_time, activation, message_bytes, 8),)
    if result.success:
        relay = first_relay(result.state, pending)
        if relay is not None:
            commands += (TimedCommand(suspicion_time + durations.for_action(activation), relay, 32),)
    return commands, observation
