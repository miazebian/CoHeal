"""Bounded breadth-first recovery reachability for a supplied finite action catalog."""

from collections import deque
from dataclasses import dataclass
from enum import Enum

from coheal.simulation.actions import AssignRelay, ExecutionEvent, SimulationAction, apply_action
from coheal.simulation.state import SimulationState


class ReachabilityStatus(str, Enum):
    RECOVERABLE = "RECOVERABLE"
    DEADLOCK = "DEADLOCK"
    INCONCLUSIVE = "INCONCLUSIVE"
    NO_BLOCKED_TASKS = "NO_BLOCKED_TASKS"


@dataclass(frozen=True)
class ReachabilityResult:
    status: ReachabilityStatus
    blocked_tasks: frozenset[str]
    witness: tuple[ExecutionEvent, ...]
    explored_states: int
    reasons: tuple[str, ...]
    restored_tasks: frozenset[str] = frozenset()

    @property
    def gamma(self) -> int | None:
        if self.status is ReachabilityStatus.RECOVERABLE:
            return 1
        if self.status is ReachabilityStatus.DEADLOCK:
            return 0
        return None


def initially_blocked(
    state: SimulationState, actions: tuple[SimulationAction, ...],
) -> frozenset[str]:
    """Down services that no immediate assigned relay action can restore."""
    return frozenset(
        task_id for task_id in state.services
        if not state.service_up(task_id)
        and not any(isinstance(action, AssignRelay) and action.task_id == task_id
                    and apply_action(state, action).state.service_up(task_id) for action in actions)
    )


def search_recovery(
    initial: SimulationState,
    actions: tuple[SimulationAction, ...],
    *,
    blocked_tasks: frozenset[str] | None = None,
    max_depth: int = 8,
    max_states: int = 1000,
    model_complete: bool = True,
) -> ReachabilityResult:
    """Find the shortest witness restoring any member of the initial blocked set.

    The action catalog is fixed and sorted by ID. Bounds prune new states only.
    A denied transition is unresolved when all its blocking evidence is unknown.
    """
    if max_depth < 0 or max_states < 1:
        raise ValueError("Search needs nonnegative depth and at least one state")
    if len({action.action_id for action in actions}) != len(actions):
        raise ValueError("Search action IDs must be unique")
    actions = tuple(sorted(actions, key=lambda action: action.action_id))
    blocked = initially_blocked(initial, actions) if blocked_tasks is None else frozenset(blocked_tasks)
    if any(task not in initial.services or initial.service_up(task) for task in blocked):
        raise ValueError("The blocked set must name initially down critical services")
    if not blocked:
        return ReachabilityResult(ReachabilityStatus.NO_BLOCKED_TASKS, blocked, (), 0,
                                  ("initial_blocked_set_empty",))

    queue = deque([(initial, ())])
    visited = {initial.signature()}
    depth_cutoffs = set()
    state_cutoff = False
    unknown_evidence = False
    explored = 0
    while queue:
        state, trace = queue.popleft()
        explored += 1
        restored = frozenset(task for task in blocked if state.service_up(task))
        if restored:
            return ReachabilityResult(ReachabilityStatus.RECOVERABLE, blocked, trace, explored,
                                      ("witness_found",), restored)
        for action in actions:
            result = apply_action(state, action)
            if not result.success:
                unknown_evidence |= result.unresolved
                continue
            signature = result.state.signature()
            if signature in visited:
                continue
            if len(trace) >= max_depth:
                depth_cutoffs.add(signature)
                continue
            if len(visited) >= max_states:
                state_cutoff = True
                continue
            visited.add(signature)
            queue.append((result.state, trace + (result.event,)))

    reasons = tuple(reason for reason, encountered in (
        ("depth_limit", bool(depth_cutoffs - visited)),
        ("state_limit", state_cutoff),
        ("unknown_evidence", unknown_evidence),
        ("incomplete_action_model", not model_complete),
    ) if encountered)
    if reasons:
        return ReachabilityResult(ReachabilityStatus.INCONCLUSIVE, blocked, (), explored, reasons)
    return ReachabilityResult(ReachabilityStatus.DEADLOCK, blocked, (), explored,
                              ("finite_model_exhausted",))
