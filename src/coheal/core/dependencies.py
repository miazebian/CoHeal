"""Typed agent-infrastructure relationships and availability (III.C)."""

from dataclasses import dataclass, replace
from enum import Enum

from coheal.core.network import NetworkSnapshot


class Relationship(str, Enum):
    HOSTED_ON = "hosted_on"
    DEPENDS_ON = "depends_on"
    RESPONSIBLE_FOR_RECOVERY_OF = "responsible_for_recovery_of"
    CAN_BOOTSTRAP = "can_bootstrap"


class EntityKind(str, Enum):
    UAV = "uav"
    RECOVERY_AGENT = "recovery_agent"
    RECOVERY_SEED = "recovery_seed"
    INFRASTRUCTURE = "infrastructure"


@dataclass(frozen=True)
class EntityRef:
    kind: EntityKind
    identifier: str


@dataclass(frozen=True)
class DependencyEdge:
    source: EntityRef
    relationship: Relationship
    target: EntityRef
    # Edges with the same function are alternatives. Distinct functions are required.
    function: str | None = None


@dataclass(frozen=True)
class RequiredFunction:
    name: str
    alternatives: tuple[EntityRef, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("A required function must have a name")
        if any(target.kind not in (EntityKind.UAV, EntityKind.INFRASTRUCTURE)
               for target in self.alternatives):
            raise ValueError("Function alternatives must be UAVs or infrastructure")


@dataclass(frozen=True)
class RecoveryRole:
    role_id: str
    host: str
    required_communication_targets: tuple[str, ...] = ()
    required_functions: tuple[RequiredFunction, ...] = ()
    recovery_targets: tuple[str, ...] = ()
    enabled: bool = True

    def on_host(self, host: str) -> "RecoveryRole":
        return replace(self, host=host)

    def replacement_on_host(self, host: str) -> "RecoveryRole":
        return replace(self, host=host, enabled=True)

    @property
    def entity(self) -> EntityRef:
        return EntityRef(EntityKind.RECOVERY_AGENT, self.role_id)

    @property
    def relationships(self) -> tuple[DependencyEdge, ...]:
        # Keep legacy communication requirements as separate mandatory functions.
        legacy = tuple(RequiredFunction(f"communication:{target}",
                                        (EntityRef(EntityKind.UAV, target),))
                       for target in dict.fromkeys(self.required_communication_targets))
        return _operational_edges(self.entity, self.host, legacy + self.required_functions) + tuple(
            DependencyEdge(self.entity, Relationship.RESPONSIBLE_FOR_RECOVERY_OF,
                           EntityRef(EntityKind.UAV, target))
            for target in self.recovery_targets
        )


@dataclass(frozen=True)
class RecoverySeed:
    host: str
    ready: bool = True
    policy_image_available: bool = True
    required_state_available: bool = True
    seed_id: str | None = None
    required_functions: tuple[RequiredFunction, ...] = ()
    bootstrap_roles: tuple[str, ...] = ()

    @property
    def entity(self) -> EntityRef:
        return EntityRef(EntityKind.RECOVERY_SEED, self.seed_id or self.host)

    @property
    def relationships(self) -> tuple[DependencyEdge, ...]:
        return _operational_edges(self.entity, self.host, self.required_functions) + tuple(
            DependencyEdge(self.entity, Relationship.CAN_BOOTSTRAP,
                           EntityRef(EntityKind.RECOVERY_AGENT, role))
            for role in self.bootstrap_roles
        )


def replacement_role(role: RecoveryRole, host: str, network: NetworkSnapshot) -> RecoveryRole:
    """The role as a replacement instance on ``host`` (paper Eq. 18, mu_h).

    Host-local infrastructure (a resource hosted on the role's OLD host and named
    ``<kind>:<old host>``, e.g. its own compute or power) is re-bound to the
    resource of the same kind on the NEW host. Communication requirements and
    infrastructure hosted elsewhere stay unchanged. If the new host has no
    such resource, the old binding is kept, so the replacement is honestly
    reported as not operational instead of silently passing.
    """
    old = role.host
    suffix = ":" + old
    functions = []
    for function in role.required_functions:
        alternatives = []
        for target in function.alternatives:
            resource = network.resources.get(target.identifier)
            if (target.kind is EntityKind.INFRASTRUCTURE and resource is not None
                    and resource.host == old and target.identifier.endswith(suffix)):
                local = target.identifier[:-len(suffix)] + ":" + host
                moved = network.resources.get(local)
                if moved is not None and moved.host == host:
                    target = EntityRef(EntityKind.INFRASTRUCTURE, local)
            alternatives.append(target)
        functions.append(replace(function, alternatives=tuple(alternatives)))
    return replace(role.replacement_on_host(host), required_functions=tuple(functions))


def _operational_edges(
    entity: EntityRef, host: str, functions: tuple[RequiredFunction, ...],
) -> tuple[DependencyEdge, ...]:
    names = {function.name for function in functions}
    if len(names) != len(functions):
        raise ValueError("Required function names must be unique within an entity")
    return (DependencyEdge(entity, Relationship.HOSTED_ON, EntityRef(EntityKind.UAV, host)),) + tuple(
        DependencyEdge(entity, Relationship.DEPENDS_ON, target, function.name)
        for function in functions
        for target in function.alternatives
    )


def operationally_available(entity: RecoveryRole | RecoverySeed, network: NetworkSnapshot) -> bool:
    """Evaluate operational prerequisites against the offline snapshot."""
    if isinstance(entity, RecoveryRole) and not entity.enabled:
        return False
    alternatives = {function.name: [] for function in entity.required_functions}
    for edge in entity.relationships:
        if edge.relationship is Relationship.HOSTED_ON:
            if not network.is_operational(edge.target.identifier):
                return False
        elif edge.relationship is Relationship.DEPENDS_ON:
            alternatives.setdefault(edge.function, []).append(edge.target)
    return all(
        any(_feasible(target, entity.host, network) for target in targets)
        for targets in alternatives.values()
    )


def _feasible(target: EntityRef, host: str, network: NetworkSnapshot) -> bool:
    if target.kind is EntityKind.UAV:
        return network.reachable(host, target.identifier)
    resource = network.resources.get(target.identifier)
    return resource is not None and resource.operational and network.reachable(host, resource.host)


def observe_operational_availability(
    observer: str, entity: RecoveryRole | RecoverySeed, network: NetworkSnapshot,
) -> bool | None:
    """Return modeled status if it can report to the observer, otherwise unknown.

    Assumes a status reporter on the host and uses the oracle for its report.
    """
    if not network.reachable(entity.host, observer):
        return None
    return operationally_available(entity, network)
