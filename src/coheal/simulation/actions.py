"""Executable transitions for the offline recovery simulation."""

from dataclasses import dataclass, replace

from coheal.core.dependencies import operationally_available, replacement_role
from coheal.core.feasibility import CheckStatus, evaluate_action
from coheal.core.network import Link
from coheal.reconstruction.evaluate import evaluate_reconstruction
from coheal.simulation.state import ActiveInstance, SimulationState


@dataclass(frozen=True)
class Actor:
    role_id: str
    instance_id: str


@dataclass(frozen=True)
class AssignRelay:
    action_id: str
    actor: Actor
    task_id: str
    candidate_id: str
    provider: str
    links: tuple[Link, ...] = ()
    energy_cost: int = 1

    def __post_init__(self) -> None:
        if type(self.energy_cost) is not int or self.energy_cost <= 0:
            raise ValueError("Relay energy cost must be a positive integer")


@dataclass(frozen=True)
class ActivateRoute:
    action_id: str
    actor: Actor
    controller: str
    links: tuple[Link, ...]
    energy_host: str | None = None
    energy_cost: int = 0

    def __post_init__(self) -> None:
        if (type(self.energy_cost) is not int or self.energy_cost < 0
                or (self.energy_cost and not any(
                    self.energy_host in (link.source, link.target) for link in self.links
                ))):
            raise ValueError("Route energy requires a nonnegative cost and a charged link endpoint")


@dataclass(frozen=True)
class ReassignTask:
    action_id: str
    actor: Actor
    task_id: str
    new_role_id: str


@dataclass(frozen=True)
class Reconstruct:
    action_id: str
    seed_id: str
    role_id: str
    host: str
    instance_id: str
    energy_cost: int = 0

    def __post_init__(self) -> None:
        if type(self.energy_cost) is not int or self.energy_cost < 0:
            raise ValueError("Bootstrap energy cost must be a nonnegative integer")


@dataclass(frozen=True)
class Noop:
    action_id: str = "noop"


@dataclass(frozen=True)
class ActivateStandby:
    action_id: str
    role_id: str
    standby_id: str
    energy_cost: int = 1
    cold: bool = False
    host: str | None = None

    def __post_init__(self) -> None:
        if type(self.energy_cost) is not int or self.energy_cost < 0:
            raise ValueError("Failover energy must be a nonnegative integer")


SimulationAction = AssignRelay | ActivateRoute | ReassignTask | Reconstruct | ActivateStandby | Noop


@dataclass(frozen=True)
class Blocker:
    code: str
    detail: str
    unknown: bool = False


@dataclass(frozen=True)
class ExecutionEvent:
    action_id: str
    action_type: str
    success: bool
    reason: str
    blockers: tuple[Blocker, ...]
    resulting_state: dict[str, object]


@dataclass(frozen=True)
class ExecutionResult:
    state: SimulationState
    event: ExecutionEvent

    @property
    def success(self) -> bool:
        return self.event.success

    @property
    def unresolved(self) -> bool:
        return bool(self.event.blockers) and all(blocker.unknown for blocker in self.event.blockers)


def _result(
    state: SimulationState, action: SimulationAction, reason: str,
    blockers: tuple[Blocker, ...] = (),
) -> ExecutionResult:
    return ExecutionResult(state, ExecutionEvent(
        action.action_id, type(action).__name__, not blockers, reason, blockers, state.summary(),
    ))


def _reject(state: SimulationState, action: SimulationAction, *blockers: Blocker) -> ExecutionResult:
    return _result(state, action, "preconditions not met", blockers)


def _command_blocker(state: SimulationState, actor: Actor) -> Blocker | None:
    instance = state.instances.get(actor.role_id)
    if instance is None or instance.instance_id != actor.instance_id:
        return Blocker("inactive_instance", actor.instance_id)
    if state.command_owners.get(actor.role_id) != actor.instance_id:
        return Blocker("command_authority_missing", actor.instance_id)
    if not operationally_available(instance.role, state.network):
        return Blocker("actor_unavailable", actor.instance_id)
    return None


def _link_blockers(state: SimulationState, controller: str, links: tuple[Link, ...]) -> list[Blocker]:
    network = state.network
    blockers = []
    for link in links:
        path = f"{link.source} -> {link.target}"
        if link not in state.physical_links:
            blockers.append(Blocker("link_not_physically_modeled", path))
        elif controller not in (link.source, link.target):
            blockers.append(Blocker("controller_not_link_endpoint", path))
        elif not (network.is_operational(link.source) and network.is_operational(link.target)):
            blockers.append(Blocker("link_endpoint_unavailable", path))
        elif (link.delivery_ratio < network.minimum_delivery_ratio
              or link.latency_ms > network.maximum_link_latency_ms):
            blockers.append(Blocker("link_quality_insufficient", path))
    return blockers


def _activate_links(state: SimulationState, links: tuple[Link, ...]) -> SimulationState:
    active = tuple(dict.fromkeys(state.network.links + links))
    return replace(state, network=replace(state.network, links=active))


def _reconstruct(state: SimulationState, action: Reconstruct) -> ExecutionResult:
    seed = state.seeds.get(action.seed_id)
    incumbent = state.instances.get(action.role_id)
    if seed is None or incumbent is None:
        return _reject(state, action, Blocker("unknown_seed_or_role", "Seed and role must be modeled"))
    if action.role_id not in seed.bootstrap_roles:
        return _reject(state, action, Blocker("seed_role_not_configured", action.role_id))
    if (action.role_id, action.instance_id) in state.used_instances:
        return _reject(state, action, Blocker("instance_identity_already_used", action.instance_id))
    result = evaluate_reconstruction(
        state.network, seed, action.host, incumbent.role, (), state.bootstrap_permits,
    )
    checks = (
        ("seed_not_ready", result.seed_ready),
        ("seed_unavailable", result.seed_operational),
        ("replacement_host_unavailable", result.replacement_host_available),
        ("bootstrap_route_unavailable", result.bootstrap_route),
        ("image_or_state_unavailable", result.software_and_state),
        ("bootstrap_authority_missing", result.authority_valid),
    )
    blockers = [Blocker(code, action.role_id) for code, passed in checks if not passed]
    budget_key = (action.host, "energy")
    remaining = state.budgets.get(budget_key)
    budgets = state.budgets
    if action.energy_cost:
        if remaining is None or remaining < action.energy_cost:
            blockers.append(Blocker("bootstrap_energy_insufficient", action.host, remaining is None))
        else:
            budgets = {**state.budgets, budget_key: remaining - action.energy_cost}
    if blockers:
        return _reject(state, action, *blockers)
    replacement = ActiveInstance(replacement_role(incumbent.role, action.host, state.network),
                                 action.instance_id)
    updated = replace(
        state, instances={**state.instances, action.role_id: replacement},
        command_owners={**state.command_owners, action.role_id: action.instance_id},
        budgets=budgets,
    )
    return _result(updated, action, "replacement installed and command authority transferred")


def _assign_relay(state: SimulationState, action: AssignRelay) -> ExecutionResult:
    service = state.services.get(action.task_id)
    if service is None:
        return _reject(state, action, Blocker("unknown_task", action.task_id))
    if action.actor.role_id not in service.task.responsible_role_ids:
        return _reject(state, action, Blocker("actor_not_assigned", action.task_id))
    candidate = next((item for item in service.task.candidate_actions
                      if item.action_id == action.candidate_id), None)
    if candidate is None or candidate.command_target != action.provider:
        return _reject(state, action, Blocker("relay_candidate_mismatch", action.candidate_id))
    if not state.network.is_operational(action.provider):
        return _reject(state, action, Blocker("provider_unavailable", action.provider))
    if service.provider == action.provider and set(action.links) <= set(state.network.links):
        return _reject(state, action, Blocker("relay_configuration_unchanged", action.provider))

    role = state.instances[action.actor.role_id].role
    feasibility = evaluate_action(role, candidate, state.network, task=service.task,
                                  evidence=state.evidence())
    blockers = [
        Blocker(check.factor.value, check.requirement, check.status is CheckStatus.UNKNOWN)
        for check in feasibility.blockers
    ]
    capabilities = state.capabilities.get(action.provider)
    if capabilities is None or "relay" not in capabilities:
        blockers.append(Blocker("relay_capability_missing", action.provider, capabilities is None))
    budget_key = (action.provider, "energy")
    remaining = state.budgets.get(budget_key)
    if remaining is None or remaining < action.energy_cost:
        blockers.append(Blocker("relay_energy_insufficient", action.provider, remaining is None))
    blockers.extend(_link_blockers(state, action.provider, action.links))
    if blockers:
        return _reject(state, action, *blockers)
    updated = replace(
        _activate_links(state, action.links),
        services={**state.services, action.task_id: replace(service, provider=action.provider)},
        budgets={**state.budgets, budget_key: remaining - action.energy_cost},
    )
    return _result(updated, action, "relay configured and provider energy spent")


def _activate_standby(state: SimulationState, action: ActivateStandby) -> ExecutionResult:
    instance = state.standbys.get(action.standby_id)
    if instance is None or instance.role.role_id != action.role_id:
        return _reject(state, action, Blocker("standby_not_provisioned", action.standby_id))
    if (action.role_id, instance.instance_id) in state.used_instances:
        return _reject(state, action, Blocker("instance_identity_already_used", instance.instance_id))
    host = action.host or instance.role.host
    key = (host, "energy")
    remaining = state.budgets.get(key)
    blockers = []
    if not (state.network.is_operational(host) and state.network.nodes[host].can_host_recovery):
        blockers.append(Blocker("standby_host_unavailable", host))
    if not operationally_available(instance.role, state.network):
        blockers.append(Blocker("standby_dependencies_unavailable", instance.instance_id))
    if action.host is not None and not action.cold and action.host != instance.role.host:
        blockers.append(Blocker("warm_standby_host_fixed", host))
    if action.cold and not state.network.reachable(instance.role.host, host):
        blockers.append(Blocker("cold_artifact_route_unavailable", host))
    if not state.bootstrap_permits.permits(action.role_id, host):
        blockers.append(Blocker("standby_authority_missing", host))
    budgets = state.budgets
    if action.energy_cost:
        if remaining is None or remaining < action.energy_cost:
            blockers.append(Blocker("failover_energy_insufficient", host, remaining is None))
        else:
            budgets = {**budgets, key: remaining - action.energy_cost}
    if blockers:
        return _reject(state, action, *blockers)
    activated = (ActiveInstance(replacement_role(state.instances[action.role_id].role, host, state.network),
                                instance.instance_id) if action.cold else instance)
    updated = replace(state, instances={**state.instances, action.role_id: activated},
                      command_owners={**state.command_owners, action.role_id: instance.instance_id},
                      budgets=budgets)
    return _result(updated, action, "warm standby activated and command authority transferred")


def apply_action(state: SimulationState, action: SimulationAction) -> ExecutionResult:
    """Return a new state and assessment, or the original state with rejection reasons."""
    if isinstance(action, Noop):
        return _result(state, action, "no state change")
    if isinstance(action, Reconstruct):
        return _reconstruct(state, action)
    if isinstance(action, ActivateStandby):
        return _activate_standby(state, action)
    blocker = _command_blocker(state, action.actor)
    if blocker is not None:
        return _reject(state, action, blocker)

    if isinstance(action, AssignRelay):
        return _assign_relay(state, action)
    if isinstance(action, ActivateRoute):
        role = state.instances[action.actor.role_id].role
        blockers = _link_blockers(state, action.controller, action.links)
        if not state.network.reachable(role.host, action.controller):
            blockers.append(Blocker("route_controller_unreachable", action.controller))
        if set(action.links) <= set(state.network.links):
            blockers.append(Blocker("route_configuration_unchanged", action.controller))
        budgets = state.budgets
        if action.energy_cost:
            key = (action.energy_host, "energy")
            remaining = budgets.get(key)
            if remaining is None or remaining < action.energy_cost:
                blockers.append(Blocker("route_energy_insufficient", action.energy_host, remaining is None))
            else:
                budgets = {**budgets, key: remaining - action.energy_cost}
        if blockers:
            return _reject(state, action, *blockers)
        updated = _activate_links(state, action.links)
        return _result(replace(updated, budgets=budgets), action, "physical route enabled")

    service = state.services.get(action.task_id)
    if service is None:
        return _reject(state, action, Blocker("unknown_task", action.task_id))
    receiver = state.instances.get(action.new_role_id)
    if receiver is None:
        return _reject(state, action, Blocker("unknown_receiving_role", action.new_role_id))
    blocker = _command_blocker(state, Actor(action.new_role_id, receiver.instance_id))
    if blocker is not None:
        return _reject(state, action, blocker)
    issuer = state.instances[action.actor.role_id]
    if not state.network.reachable(issuer.role.host, receiver.role.host):
        return _reject(state, action, Blocker("receiving_role_unreachable", action.new_role_id))
    assignment = frozenset({action.new_role_id})
    if service.task.responsible_role_ids == assignment:
        return _reject(state, action, Blocker("assignment_unchanged", action.new_role_id))
    updated = replace(state, services={
        **state.services, action.task_id: replace(
            service, task=replace(service.task, responsible_role_ids=assignment),
        ),
    })
    return _result(updated, action, "task transferred to an authorized operational role")
