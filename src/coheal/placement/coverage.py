"""Weighted scenario set cover for small offline placement instances, III.G."""

from dataclasses import dataclass
from itertools import combinations
from math import inf, isfinite


@dataclass(frozen=True)
class PlacementResult:
    selected: tuple[str, ...]
    total_cost: float
    covered_scenarios: frozenset[str]


def _validate(costs: dict[str, float], coverage: dict[str, set[str]], scenarios: set[str]) -> None:
    if set(costs) != set(coverage):
        raise ValueError("Every candidate needs both a cost and a coverage set")
    if any(not isfinite(cost) or cost <= 0 for cost in costs.values()):
        raise ValueError("Each seed cost must be positive")
    if any(not covered <= scenarios for covered in coverage.values()):
        raise ValueError("Candidate coverage contains unknown scenario")


def exact_placement(
    costs: dict[str, float], coverage: dict[str, set[str]], scenarios: set[str]
) -> PlacementResult | None:
    """Exhaustive optimal set cover. Exponential: small instances ONLY."""
    _validate(costs, coverage, scenarios)
    if not scenarios:
        return PlacementResult((), 0.0, frozenset())
    names = tuple(sorted(costs))
    best: tuple[str, ...] | None = None
    best_cost = inf
    for size in range(1, len(names) + 1):
        for selection in combinations(names, size):
            covered = set().union(*(coverage[s] for s in selection))
            cost = sum(costs[s] for s in selection)
            if scenarios <= covered and (cost < best_cost or
                (cost == best_cost and (best is None or selection < best))):
                best, best_cost = selection, cost
    if best is None:
        return None
    return PlacementResult(best, best_cost, frozenset(scenarios))


def greedy_placement(
    costs: dict[str, float], coverage: dict[str, set[str]], scenarios: set[str]
) -> PlacementResult | None:
    """Choose max newly covered scenarios per unit cost (not always optimal)."""
    _validate(costs, coverage, scenarios)
    uncovered = set(scenarios)
    selected: list[str] = []
    while uncovered:
        candidates = [s for s in sorted(costs) if s not in selected and coverage[s] & uncovered]
        if not candidates:
            return None
        chosen = min(candidates, key=lambda s: (-len(coverage[s] & uncovered) / costs[s], s))
        selected.append(chosen)
        uncovered -= coverage[chosen]
    return PlacementResult(tuple(selected), sum(costs[s] for s in selected), frozenset(scenarios))
