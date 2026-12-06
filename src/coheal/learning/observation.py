"""Conservative local telemetry for the two-role recovery environment."""

from dataclasses import dataclass, replace

from coheal.core.dependencies import operationally_available
from coheal.simulation.actions import ActivateRoute, Actor, AssignRelay, ReassignTask, apply_action
from coheal.simulation.state import SimulationState

ROLES = ("R1", "R2")
UNKNOWN = -1.0

Command = ActivateRoute | AssignRelay | ReassignTask


@dataclass(frozen=True)
class LocalView:
    projected: SimulationState
    reporters: frozenset[str]
    task_status: dict[str, bool]
    operational: float


def local_view(state: SimulationState, role_id: str) -> LocalView:
    """Receive current packets only from live hosts with a directed return path.

    Reporters advertise their outgoing links and local inventories. A task
    controller at its fixed source publishes assignment and service status.
    """
    own = state.instances[role_id]
    host = own.role.host
    network = state.network
    reporters = frozenset(node for node in network.nodes if network.reachable(node, host))
    tasks = frozenset(task for task, service in state.services.items() if service.source in reporters)
    projected = replace(
        state,
        network=replace(
            network,
            nodes={node: uav if node in reporters else replace(uav, operational=False)
                   for node, uav in network.nodes.items()},
            links=tuple(link for link in network.links
                        if {link.source, link.target} <= reporters),
            resources={name: resource for name, resource in network.resources.items()
                       if resource.host in reporters},
        ),
        physical_links=frozenset(link for link in state.physical_links
                                 if {link.source, link.target} <= reporters),
        permanently_failed=frozenset(),
        instances={name: instance if instance.role.host in reporters
                   else replace(instance, role=replace(instance.role, enabled=False))
                   for name, instance in state.instances.items()},
        command_owners={name: owner for name, owner in state.command_owners.items()
                        if name == role_id or state.instances[name].role.host in reporters},
        services={task: service if task in tasks else replace(
            service, provider=None, task=replace(service.task, responsible_role_ids=frozenset()),
        ) for task, service in state.services.items()},
        capabilities={node: value for node, value in state.capabilities.items() if node in reporters},
        budgets={key: value for key, value in state.budgets.items() if key[0] in reporters},
        prerequisites={key: value for key, value in state.prerequisites.items() if key[0] in tasks},
        physical_access={key: value for key, value in state.physical_access.items() if key[0] == host},
        seeds={}, standbys={},
    )
    if not own.role.enabled or not network.is_operational(host):
        operational = 0.0
    else:
        operational = 1.0 if operationally_available(own.role, projected.network) else UNKNOWN
    return LocalView(projected, reporters, {task: state.service_up(task) for task in tasks}, operational)


def bind(command: Command, state: SimulationState, role_id: str) -> Command:
    return replace(command, actor=Actor(role_id, state.instances[role_id].instance_id))


def available(view: LocalView, role_id: str, command: Command) -> bool:
    if view.operational != 1:
        return False
    if isinstance(command, (AssignRelay, ReassignTask)) and view.task_status.get(command.task_id) is not False:
        return False
    return apply_action(view.projected, bind(command, view.projected, role_id)).success
