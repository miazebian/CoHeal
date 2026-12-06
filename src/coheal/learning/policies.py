"""Decentralized validation policies that consume a single role's mask."""

from random import Random


def rule_based_action(observation: tuple[float, ...], mask: tuple[bool, ...]) -> int:
    """Prefer relay assignment, then route activation, then a task handoff."""
    return next(index for index in (2, 1, 3, 0) if mask[index])


def resource_rule(observation: tuple[float, ...], mask: tuple[bool, ...],
                  fields: tuple[str, ...]) -> int:
    """Reserve energy for a known relay action before spending it on a route."""
    if mask[2]:
        return 2
    row = dict(zip(fields, observation))
    route = row.get("quote:1:energy", -1)
    budget = row.get("quote:1:budget", -1)
    relay = row.get("quote:2:energy", -1)
    # The benchmark's quoted route and relay share the same energy account.
    if mask[1] and route > 0 and budget >= 0 and relay > 0 and budget < route + relay:
        return 0
    return rule_based_action(observation, mask)


class RandomValidPolicy:
    def __init__(self, seed: int) -> None:
        self._random = Random(seed)

    def __call__(self, observation: tuple[float, ...], mask: tuple[bool, ...]) -> int:
        return self._random.choice([index for index, valid in enumerate(mask) if valid])
