"""Immutable state for the finite offline recovery model."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from coheal.core.dependencies import EntityRef, RecoveryRole, RecoverySeed, operationally_available
from coheal.core.feasibility import FeasibilityEvidence, RecoveryTask, TaskFeasibility, evaluate_task
from coheal.core.network import Link, NetworkSnapshot
from coheal.reconstruction.authority import AuthorityPermits


@dataclass(frozen=True)
class ActiveInstance:
    role: RecoveryRole
    instance_id: str


@dataclass(frozen=True)
class CriticalService:
    task: RecoveryTask
    source: str
    destination: str
    provider: str | None = None


@dataclass(frozen=True)
class SimulationState:
    network: NetworkSnapshot
    physical_links: frozenset[Link]
    permanently_failed: frozenset[str]
    instances: Mapping[str, ActiveInstance]
    seeds: Mapping[str, RecoverySeed]
    services: Mapping[str, CriticalService]
    command_owners: Mapping[str, str]
    bootstrap_permits: AuthorityPermits = AuthorityPermits()
    capabilities: Mapping[str, frozenset[str]] = field(default_factory=dict)
    budgets: Mapping[tuple[str, str], int] = field(default_factory=dict)
    prerequisites: Mapping[tuple[str, str], bool] = field(default_factory=dict)
    physical_access: Mapping[tuple[str, EntityRef], bool] = field(default_factory=dict)
    used_instances: frozenset[tuple[str, str]] = frozenset()
    standbys: Mapping[str, ActiveInstance] = field(default_factory=dict)

    def __post_init__(self) -> None:
        network = replace(
            self.network,
            nodes=MappingProxyType(dict(self.network.nodes)),
            links=tuple(self.network.links),
            resources=MappingProxyType(dict(self.network.resources)),
        )
        object.__setattr__(self, "network", network)
        for name in ("instances", "seeds", "services", "command_owners", "budgets",
                     "prerequisites", "physical_access", "standbys"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "capabilities", MappingProxyType({
            host: frozenset(capabilities) for host, capabilities in self.capabilities.items()
        }))
        object.__setattr__(self, "physical_links", frozenset(self.physical_links))
        object.__setattr__(self, "permanently_failed", frozenset(self.permanently_failed))
        object.__setattr__(self, "bootstrap_permits",
                           AuthorityPermits(frozenset(self.bootstrap_permits.permitted_role_hosts)))
        if any(name not in network.nodes or network.is_operational(name)
               for name in self.permanently_failed):
            raise ValueError("Permanent failures must name down UAVs")
        if not set(network.links) <= self.physical_links:
            raise ValueError("An active link must be physically modeled")
        if any(link.source not in network.nodes or link.target not in network.nodes
               for link in self.physical_links):
            raise ValueError("Physical links must name known UAVs")
        for role_id, instance in self.instances.items():
            if role_id != instance.role.role_id or instance.role.host not in network.nodes:
                raise ValueError("Invalid active recovery instance")
        for role_id, instance_id in self.command_owners.items():
            if role_id not in self.instances or self.instances[role_id].instance_id != instance_id:
                raise ValueError("Command authority must name the current instance")
        for standby_id, instance in self.standbys.items():
            if (standby_id != instance.instance_id or instance.role.role_id not in self.instances
                    or instance.role.host not in network.nodes):
                raise ValueError("Invalid provisioned warm standby")
        for task_id, service in self.services.items():
            if task_id != service.task.task_id or not {service.source, service.destination} <= network.nodes.keys():
                raise ValueError("Invalid critical service")
            if service.provider is not None and service.provider not in network.nodes:
                raise ValueError("Unknown service provider")
            if not service.task.responsible_role_ids <= self.instances.keys():
                raise ValueError("Assignments must name configured roles")
        if any(seed.host not in network.nodes for seed in self.seeds.values()):
            raise ValueError("Unknown Seed host")
        if any(type(amount) is not int or amount < 0 for amount in self.budgets.values()):
            raise ValueError("Resource budgets must be nonnegative integers")
        object.__setattr__(self, "used_instances", self.used_instances | frozenset(
            (role_id, instance.instance_id) for role_id, instance in self.instances.items()
        ))

    def service_up(self, task_id: str) -> bool:
        service = self.services[task_id]
        return (service.provider is not None
                and self.network.reachable(service.source, service.provider)
                and self.network.reachable(service.provider, service.destination))

    def evidence(self) -> FeasibilityEvidence:
        return FeasibilityEvidence(
            capabilities={role_id: self.capabilities[instance.role.host]
                          for role_id, instance in self.instances.items()
                          if instance.role.host in self.capabilities},
            resources={(role_id, resource): amount
                       for role_id, instance in self.instances.items()
                       for (uav, resource), amount in self.budgets.items()
                       if instance.role.host == uav},
            physical_access={(role_id, target): access
                             for role_id, instance in self.instances.items()
                             for (uav, target), access in self.physical_access.items()
                             if instance.role.host == uav},
            prerequisites=self.prerequisites,
        )

    def task_feasibility(self, task_id: str) -> TaskFeasibility:
        return evaluate_task(
            self.services[task_id].task,
            tuple(instance.role for _, instance in sorted(self.instances.items())),
            self.network, evidence=self.evidence(),
        )

    def summary(self) -> dict[str, object]:
        return {
            "permanently_failed": sorted(self.permanently_failed),
            "instances": {
                role_id: {
                    "id": instance.instance_id, "host": instance.role.host,
                    "operational": operationally_available(instance.role, self.network),
                    "authorized": self.command_owners.get(role_id) == instance.instance_id,
                }
                for role_id, instance in sorted(self.instances.items())
            },
            "seeds": {name: {"ready": seed.ready, "operational": operationally_available(seed, self.network)}
                      for name, seed in sorted(self.seeds.items())},
            "services": {
                task_id: {
                    "up": self.service_up(task_id), "provider": service.provider,
                    "assigned_roles": sorted(service.task.responsible_role_ids),
                    "task_feasible": report.feasible,
                    "assignment_infeasible": {pair.role_id: pair.infeasible_assignment
                                              for pair in report.assignments},
                }
                for task_id, service in sorted(self.services.items())
                for report in (self.task_feasibility(task_id),)
            },
            "active_links": sorted({(link.source, link.target) for link in self.network.links}),
            "budgets": [{"uav": uav, "resource": resource, "remaining": amount}
                        for (uav, resource), amount in sorted(self.budgets.items())],
        }

    def signature(self) -> tuple:
        """Canonical state independent of mapping and link insertion order."""
        return (
            frozenset(self.network.nodes.items()), frozenset(self.network.resources.items()),
            self.network.minimum_delivery_ratio, self.network.maximum_link_latency_ms,
            self.physical_links, self.permanently_failed, frozenset(self.seeds.items()),
            frozenset(self.network.links), frozenset(self.instances.items()),
            frozenset(self.services.items()), frozenset(self.command_owners.items()),
            self.bootstrap_permits, frozenset(self.capabilities.items()),
            frozenset(self.budgets.items()), self.used_instances,
            frozenset(self.prerequisites.items()), frozenset(self.physical_access.items()),
            frozenset(self.standbys.items()),
        )
