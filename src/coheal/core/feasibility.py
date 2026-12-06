"""Immediate recovery-action and assignment feasibility (III.E, equations 12-15)."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite

from coheal.core.dependencies import (
    EntityKind, EntityRef, RecoveryRole, observe_operational_availability,
    operationally_available,
)
from coheal.core.network import NetworkSnapshot


@dataclass(frozen=True)
class ResourceRequirement:
    resource: str
    minimum: float

    def __post_init__(self) -> None:
        if not isfinite(self.minimum) or self.minimum < 0:
            raise ValueError("A resource minimum must be finite and nonnegative")


@dataclass(frozen=True)
class RecoveryAction:
    action_id: str
    critical_task_id: str
    command_target: str | None
    required_capabilities: tuple[str, ...] = ()
    requires_physical_access: bool = False
    required_resources: tuple[ResourceRequirement, ...] = ()
    prerequisites: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecoveryTask:
    task_id: str
    target: EntityRef
    candidate_actions: tuple[RecoveryAction, ...] = ()
    responsible_role_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.target.kind not in (EntityKind.UAV, EntityKind.INFRASTRUCTURE):
            raise ValueError("A recovery target must be a UAV or infrastructure resource")
        if any(action.critical_task_id != self.task_id for action in self.candidate_actions):
            raise ValueError("A candidate action refers to another task")
        if len({action.action_id for action in self.candidate_actions}) != len(self.candidate_actions):
            raise ValueError("Candidate action IDs must be unique within a task")


@dataclass(frozen=True)
class FeasibilityEvidence:
    """Supplied facts for one evaluation, keyed by role, path, or task.

    Each supplied capability set is complete for that role. Missing entries
    elsewhere represent unknown facts. In observer mode, communication access
    uses supplied directed path evidence, and role status needs a reachable report.
    """

    capabilities: Mapping[str, frozenset[str]] = field(default_factory=dict)
    resources: Mapping[tuple[str, str], float] = field(default_factory=dict)
    physical_access: Mapping[tuple[str, EntityRef], bool] = field(default_factory=dict)
    prerequisites: Mapping[tuple[str, str], bool] = field(default_factory=dict)
    communication_access: Mapping[tuple[str, str], bool] = field(default_factory=dict)
    observer: str | None = None

    def __post_init__(self) -> None:
        if any(not isfinite(amount) or amount < 0 for amount in self.resources.values()):
            raise ValueError("Available resources must be finite and nonnegative")


class Factor(str, Enum):
    OPERATIONAL = "operational"
    CAPABILITY = "capability"
    ACCESS = "access"
    RESOURCE = "resource"
    PREREQUISITE = "prerequisite"


class CheckStatus(str, Enum):
    SATISFIED = "satisfied"
    CONFIRMED_UNSATISFIED = "confirmed_unsatisfied"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FeasibilityCheck:
    factor: Factor
    requirement: str
    status: CheckStatus


@dataclass(frozen=True)
class ActionFeasibility:
    action_id: str
    checks: tuple[FeasibilityCheck, ...]

    @property
    def blockers(self) -> tuple[FeasibilityCheck, ...]:
        return tuple(check for check in self.checks if check.status is not CheckStatus.SATISFIED)

    @property
    def feasible(self) -> int:
        """Equation (12), with unknown factors conservatively valued at zero."""
        return int(not self.blockers)


@dataclass(frozen=True)
class AssignmentFeasibility:
    role_id: str
    assigned: bool
    actions: tuple[ActionFeasibility, ...]

    @property
    def feasible(self) -> int:
        """Equation (13)."""
        return max((action.feasible for action in self.actions), default=0)

    @property
    def infeasible_assignment(self) -> int:
        """Equation (14)."""
        return int(self.assigned) * (1 - self.feasible)


@dataclass(frozen=True)
class TaskFeasibility:
    task_id: str
    assignments: tuple[AssignmentFeasibility, ...]

    @property
    def feasible(self) -> int:
        """Equation (15), over all configured roles."""
        return max((assignment.feasible for assignment in self.assignments), default=0)


def _check(factor: Factor, requirement: str, value: bool | None) -> FeasibilityCheck:
    if value is None:
        return FeasibilityCheck(factor, requirement, CheckStatus.UNKNOWN)
    status = CheckStatus.SATISFIED if value else CheckStatus.CONFIRMED_UNSATISFIED
    return FeasibilityCheck(factor, requirement, status)


def evaluate_action(
    role: RecoveryRole,
    action: RecoveryAction,
    network: NetworkSnapshot,
    *,
    task: RecoveryTask | None = None,
    evidence: FeasibilityEvidence | None = None,
) -> ActionFeasibility:
    """Evaluate every requirement against oracle topology or supplied local evidence."""
    if task is not None and action.critical_task_id != task.task_id:
        raise ValueError("The action refers to another task")
    evidence = evidence if evidence is not None else FeasibilityEvidence()
    if evidence.observer is None:
        operational = (operationally_available(role, network)
                       if role.host in network.nodes else None)
    else:
        operational = observe_operational_availability(evidence.observer, role, network)
    checks = [_check(Factor.OPERATIONAL, role.role_id, operational)]

    capabilities = evidence.capabilities.get(role.role_id)
    for capability in action.required_capabilities:
        checks.append(_check(Factor.CAPABILITY, capability,
                             None if capabilities is None else capability in capabilities))

    if action.command_target is not None:
        path = (role.host, action.command_target)
        if evidence.observer is not None:
            access = evidence.communication_access.get(path)
        else:
            access = network.reachable(*path) if all(node in network.nodes for node in path) else None
        checks.append(_check(Factor.ACCESS, f"communication {path[0]} -> {path[1]}", access))
    if action.requires_physical_access:
        access = None if task is None else evidence.physical_access.get((role.role_id, task.target))
        target = "task target" if task is None else f"{task.target.kind.value} {task.target.identifier}"
        checks.append(_check(Factor.ACCESS, f"physical access to {target}", access))

    for requirement in action.required_resources:
        amount = evidence.resources.get((role.role_id, requirement.resource))
        sufficient = None if amount is None else amount >= requirement.minimum
        checks.append(_check(Factor.RESOURCE,
                             f"{requirement.resource} >= {requirement.minimum}", sufficient))
    for prerequisite in action.prerequisites:
        value = evidence.prerequisites.get((action.critical_task_id, prerequisite))
        checks.append(_check(Factor.PREREQUISITE, prerequisite, value))

    return ActionFeasibility(action.action_id, tuple(checks))


def evaluate_task(
    task: RecoveryTask,
    roles: tuple[RecoveryRole, ...],
    network: NetworkSnapshot,
    *,
    evidence: FeasibilityEvidence | None = None,
) -> TaskFeasibility:
    """Evaluate candidate actions and assignment blockage for configured roles."""
    if len({role.role_id for role in roles}) != len(roles):
        raise ValueError("Configured recovery role IDs must be unique")
    return TaskFeasibility(task.task_id, tuple(
        AssignmentFeasibility(
            role.role_id,
            role.role_id in task.responsible_role_ids,
            tuple(evaluate_action(role, action, network, task=task, evidence=evidence)
                  for action in task.candidate_actions),
        )
        for role in roles
    ))


def actionable(
    role: RecoveryRole,
    action: RecoveryAction,
    network: NetworkSnapshot,
    *,
    task: RecoveryTask | None = None,
    evidence: FeasibilityEvidence | None = None,
) -> bool:
    """Compatibility wrapper for the immediate action feasibility predicate."""
    return bool(evaluate_action(role, action, network, task=task, evidence=evidence).feasible)
