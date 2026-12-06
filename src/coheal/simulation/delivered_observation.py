"""Timestamped local telemetry for deterministic architecture controllers.

The sender may inspect only its own node, outgoing links and hosted services.
The receiver sees only packets delivered by the common message bus.  Unknown
remote state is kept separate from a reported failure.
"""

from dataclasses import dataclass, replace

from coheal.core.dependencies import operationally_available
from coheal.learning.observation import LocalView, UNKNOWN
from coheal.simulation.messages import Message, MessageBus
from coheal.simulation.state import SimulationState


@dataclass(frozen=True)
class NodeTelemetry:
    node: str
    operational: bool
    outgoing: tuple
    resources: tuple
    budgets: tuple
    capabilities: frozenset[str]
    services: tuple
    roles: tuple
    prerequisites: tuple


def publish_local_reports(state: SimulationState, bus: MessageBus, time: float,
                          *, receivers: tuple[str, ...] | None = None) -> None:
    """Publish one immutable report per live host and configured receiver."""
    sequence = 0
    for source, uav in sorted(state.network.nodes.items()):
        if not uav.operational:
            continue
        payload = NodeTelemetry(
            source, uav.operational,
            tuple(link for link in state.network.links if link.source == source),
            tuple((name, resource) for name, resource in state.network.resources.items()
                  if resource.host == source),
            tuple((key, amount) for key, amount in state.budgets.items() if key[0] == source),
            state.capabilities.get(source, frozenset()),
            tuple((name, service, state.service_up(name)) for name, service in state.services.items()
                  if service.source == source),
            tuple((name, instance, state.command_owners.get(name))
                  for name, instance in state.instances.items() if instance.role.host == source),
            tuple((key, value) for key, value in state.prerequisites.items()
                  if key[0] in state.services and state.services[key[0]].source == source),
        )
        for target in (sorted(state.network.nodes) if receivers is None
                       else sorted(set(receivers))):
            if target not in state.network.nodes:
                raise ValueError("Report receiver must be a modeled node")
            sequence += 1
            bus.send(Message(source, target, "telemetry", payload, time, sequence, 64),
                     link_available=state.network.reachable(source, target))


def delivered_view(configuration: SimulationState, role_id: str, bus: MessageBus,
                   time: float, *, host_override: str | None = None) -> LocalView:
    """Build a conservative view from pre-fault configuration and delivered packets."""
    own = configuration.instances[role_id]
    host = host_override or own.role.host
    reports = {node: bus.observe(host, node, "telemetry", time)
               for node in configuration.network.nodes}
    reports = {node: report for node, report in reports.items() if report is not None}
    reporters = frozenset(reports)
    network = replace(configuration.network,
        nodes={node: replace(uav, operational=node in reporters and reports[node].operational)
               for node, uav in configuration.network.nodes.items()},
        links=tuple(link for report in reports.values() for link in report.outgoing
                    if link.target in reporters),
        resources={name: resource for report in reports.values()
                   for name, resource in report.resources})
    services = dict(configuration.services)
    task_status = {}
    for report in reports.values():
        for name, service, up in report.services:
            services[name] = service
            task_status[name] = up
    for name, service in tuple(services.items()):
        if name not in task_status:
            services[name] = replace(service, provider=None,
                task=replace(service.task, responsible_role_ids=frozenset()))
    roles = {name: (instance, owner) for report in reports.values()
             for name, instance, owner in report.roles}
    projected = replace(configuration, network=network,
        physical_links=frozenset(link for link in configuration.physical_links
                                 if link.source in reporters and link.target in reporters),
        permanently_failed=frozenset(),
        instances={name: roles[name][0] if name in roles else replace(
            instance, role=replace(instance.role, enabled=False))
            for name, instance in configuration.instances.items()},
        command_owners={name: owner for name, (_, owner) in roles.items() if owner is not None},
        services=services,
        capabilities={node: report.capabilities for node, report in reports.items()},
        budgets={key: value for report in reports.values() for key, value in report.budgets},
        prerequisites={key: value for report in reports.values()
                       for key, value in report.prerequisites},
        physical_access={key: value for key, value in configuration.physical_access.items()
                         if key[0] == host}, seeds={}, standbys={})
    if host not in reporters:
        operational = UNKNOWN
    elif role_id not in roles or not roles[role_id][0].role.enabled:
        operational = 0.0
    else:
        operational = 1.0 if operationally_available(roles[role_id][0].role, projected.network) else UNKNOWN
    return LocalView(projected, reporters, task_status, operational)
