"""Deterministic, fixed-schema scenario families for synthetic QMIX validation."""

from dataclasses import dataclass, replace
from random import Random

from coheal.learning.environment import RecoveryEnvironment, RewardWeights
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.scenarios.learning_demo import LearningVariant, make_learning_environment
from coheal.simulation.timeline import Durations

SPLITS = ("train", "validation", "held_out")


@dataclass(frozen=True)
class Scenario:
    name: str
    reconstruct: bool
    variant: LearningVariant
    impossible_reason: str | None = None

    @property
    def difficulty(self) -> str:
        if self.impossible_reason:
            return "structural_block"
        if self.variant.priced_routes:
            return "scarce_route" if self.variant.relay_energy == 1 else "route_tradeoff"
        return "seed_coordination" if self.reconstruct else "cooperation"

    @property
    def failure_category(self) -> str:
        return self.variant.permanent_block or ("relay_and_role" if self.reconstruct else "relay")

    def environment(self, weights: RewardWeights = RewardWeights(), *,
                    resource_aware: bool = False,
                    advertisements: AdvertisementSettings | None = None,
                    mask_mode: str = "dependency",
                    operational_feature: str | None = None,
                    seed_enabled: bool = True,
                    stale_claim_timeout: float = 0.0) -> RecoveryEnvironment:
        return make_learning_environment(reconstruct=self.reconstruct, variant=self.variant, weights=weights,
                                         resource_aware=resource_aware, advertisements=advertisements,
                                         mask_mode=mask_mode, operational_feature=operational_feature,
                                         seed_enabled=seed_enabled, stale_claim_timeout=stale_claim_timeout)

    @classmethod
    def from_record(cls, record: dict) -> "Scenario":
        variant = dict(record["variant"])
        variant["durations"] = Durations(**variant["durations"])
        variant["assignments"] = tuple(variant["assignments"])
        return cls(record["name"], record["reconstruct"], LearningVariant(**variant),
                   record["impossible_reason"])


def scenario_split(split: str, count: int, seed: int, *, benchmark: bool = False) -> tuple[Scenario, ...]:
    """Distinct fractional failure times separate the three deterministic families."""
    if split not in SPLITS or count < 3:
        raise ValueError("Each split needs at least three cases")
    group = SPLITS.index(split)
    rng = Random(seed + group * 1009)
    result = []
    for index in range(count):
        pattern = index % 6
        reconstruct = pattern in (1, 4)
        block = {2: "energy", 5: ("provider" if group != 1 else "storage")}.get(pattern, "")
        reason = {
            "energy": "The sole catalog relay provider has no energy and budgets cannot replenish.",
            "provider": "The sole catalog relay provider is destroyed.",
            "storage": "Required mission storage is down and no action repairs it.",
        }.get(block)
        variant = LearningVariant(
            route_active=pattern in (1, 3, 5) or (group == 2 and pattern == 0),
            extra_dependency=(index + group) % 2 == 0,
            relay_energy=0 if block == "energy" else rng.randint(2 if reconstruct else 1, 4),
            assignments=(("R2",) if pattern == 3 else ("R1", "R2") if pattern == 4 else ("R1",)),
            failure_time=(0, .25, .5)[group] + rng.randrange(2),
            remove_telemetry=bool(block and (index + group) % 2),
            fail_downlink=group == 2 and pattern in (0, 3, 4),
            permanent_block=block,
            durations=Durations(bootstrap=rng.choice((2., 2.5, 3.)),
                                route_activation=rng.choice((.5, 1., 1.5)),
                                relay_reassignment=rng.choice((1., 1.5, 2.)),
                                task_reassignment=rng.choice((.5, 1.)),
                                service_configuration=rng.choice((.5, 1.))),
            horizon=14,
        )
        if benchmark and pattern in (0, 3):
            variant = replace(variant, priced_routes=True, route_active=False,
                              relay_energy=1 if pattern == 3 else 3)
        result.append(Scenario(f"{split}-{index:03d}", reconstruct, variant, reason))
    return tuple(result)
