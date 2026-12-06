"""Observable AI-policy health monitoring and conservative local responses.

The monitor deliberately consumes decision outcomes supplied by its caller.  It
does not read a :class:`SimulationState`; offline callers may add oracle labels
to their reports, but those labels are not monitor inputs.
"""

from collections import deque
from dataclasses import asdict, dataclass
from enum import Enum
from math import isfinite, sqrt
from typing import Callable, Sequence


class OperationalHealth(str, Enum):
    ACTIVE = "ACTIVE"
    DEGRADED = "DEGRADED"
    ISOLATED = "ISOLATED"
    FAILED = "FAILED"


class AIHealth(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNKNOWN = "UNKNOWN"


class EvidenceState(str, Enum):
    CONFIRMED = "CONFIRMED"
    UNKNOWN = "UNKNOWN"


class ResponseMode(str, Enum):
    MONITOR_ONLY = "MONITOR_ONLY"
    CONSERVATIVE_FALLBACK = "CONSERVATIVE_FALLBACK"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class DecisionEvidence:
    """Locally observable result of one completed recovery decision."""

    timestamp: float
    observation: tuple[float, ...]
    observation_valid: bool
    observation_age: float
    outcome: EvidenceState
    task_completed: bool = False
    recovery_progress: float = 0.0
    unnecessary_action: bool = False
    rejected: bool = False
    energy: float | None = None
    communication_bytes: int | None = None
    difficulty: str = "default"

    def __post_init__(self) -> None:
        if (not isfinite(self.timestamp) or not isfinite(self.observation_age)
                or self.observation_age < 0 or not 0 <= self.recovery_progress <= 1
                or any(not isfinite(value) for value in self.observation)
                or self.energy is not None and (not isfinite(self.energy) or self.energy < 0)
                or self.communication_bytes is not None and self.communication_bytes < 0):
            raise ValueError("invalid decision evidence")


@dataclass(frozen=True)
class DifficultyReference:
    score_mean: float
    score_std: float
    observation_mean: tuple[float, ...]
    observation_std: tuple[float, ...]
    samples: int

    def __post_init__(self) -> None:
        if (self.samples < 1 or not isfinite(self.score_mean) or not isfinite(self.score_std)
                or self.score_std < 0 or len(self.observation_mean) != len(self.observation_std)
                or any(not isfinite(value) for value in self.observation_mean + self.observation_std)
                or any(value < 0 for value in self.observation_std)):
            raise ValueError("invalid frozen reference")


@dataclass(frozen=True)
class FrozenHealthReference:
    """Validation-only calibration from a named known-good policy."""

    policy_version: str
    artifact_digest: str
    calibrated_split: str
    by_difficulty: dict[str, DifficultyReference]

    def __post_init__(self) -> None:
        if self.calibrated_split not in ("training", "validation") or not self.by_difficulty:
            raise ValueError("Health thresholds may only use training/validation references")


@dataclass(frozen=True)
class MonitorConfig:
    window_size: int = 12
    minimum_samples: int = 4
    maximum_observation_age: float = 2.0
    minimum_coverage: float = 0.75
    degradation_margin: float = 0.25
    drift_threshold: float = 2.5
    degraded_hysteresis: int = 2
    healthy_hysteresis: int = 2
    energy_scale: float = 4.0
    communication_scale: float = 128.0

    def __post_init__(self) -> None:
        if (self.window_size < 1 or not 1 <= self.minimum_samples <= self.window_size
                or self.maximum_observation_age < 0 or not 0 <= self.minimum_coverage <= 1
                or self.degradation_margin < 0 or self.drift_threshold < 0
                or self.degraded_hysteresis < 1 or self.healthy_hysteresis < 1
                or self.energy_scale <= 0 or self.communication_scale <= 0):
            raise ValueError("invalid monitor configuration")


@dataclass(frozen=True)
class HealthAssessment:
    timestamp: float
    state: AIHealth
    confidence: float
    coverage: float
    samples: int
    verified_samples: int
    observed_score: float | None
    reference_score: float | None
    drift_score: float | None
    drift_alert: bool
    evidence: tuple[str, ...]
    policy_version: str
    artifact_digest: str

    def to_dict(self) -> dict:
        value = asdict(self)
        value["state"] = self.state.value
        return value


def decision_score(item: DecisionEvidence, config: MonitorConfig) -> float:
    """Bounded observable utility; no service restoration is counted twice."""
    progress = 1.0 if item.task_completed else item.recovery_progress
    penalty = (0.3 * item.unnecessary_action + 0.4 * item.rejected
               + 0.15 * min((item.energy or 0) / config.energy_scale, 1)
               + 0.15 * min((item.communication_bytes or 0) / config.communication_scale, 1))
    return max(-1.0, min(1.0, progress - penalty))


class PolicyHealthMonitor:
    def __init__(self, reference: FrozenHealthReference, config: MonitorConfig = MonitorConfig()) -> None:
        self.reference = reference
        self.config = config
        self.reset()

    def reset(self, instance_id: str | None = None) -> None:
        """Start a new process epoch; recurrent history and old health are not copied."""
        self.instance_id = instance_id
        self._window: deque[DecisionEvidence] = deque(maxlen=self.config.window_size)
        self._state = AIHealth.UNKNOWN
        self._bad_runs = self._good_runs = 0
        self._last: HealthAssessment | None = None

    @property
    def assessment(self) -> HealthAssessment | None:
        return self._last

    def observe(self, item: DecisionEvidence) -> HealthAssessment:
        self._window.append(item)
        self._last = self._assess(item.timestamp)
        return self._last

    def _assess(self, now: float) -> HealthAssessment:
        valid = [item for item in self._window if item.observation_valid
                 and item.observation_age <= self.config.maximum_observation_age]
        verified = [item for item in valid if item.outcome == EvidenceState.CONFIRMED]
        coverage = len(valid) / len(self._window) if self._window else 0.0
        reasons: list[str] = []
        if len(verified) < self.config.minimum_samples:
            reasons.append("insufficient_verified_samples")
        if coverage < self.config.minimum_coverage:
            reasons.append("insufficient_observation_coverage")
        missing_reference = [item.difficulty for item in verified
                             if item.difficulty not in self.reference.by_difficulty]
        if missing_reference:
            reasons.append("difficulty_reference_unavailable")
        observed = reference_score = drift = None
        drift_alert = False
        reliable = not reasons
        candidate = AIHealth.UNKNOWN
        if reliable:
            scores = [decision_score(item, self.config) for item in verified]
            expected = [self.reference.by_difficulty[item.difficulty].score_mean for item in verified]
            observed, reference_score = sum(scores) / len(scores), sum(expected) / len(expected)
            drift = self._drift(valid)
            drift_alert = drift is not None and drift > self.config.drift_threshold
            if drift_alert:
                reasons.append("observation_distribution_shift")
            if observed < reference_score - self.config.degradation_margin:
                candidate = AIHealth.DEGRADED
                reasons.append("verified_performance_below_reference")
            else:
                candidate = AIHealth.HEALTHY
                reasons.append("verified_performance_within_reference")
        if candidate == AIHealth.DEGRADED:
            self._bad_runs += 1
            self._good_runs = 0
            if self._bad_runs >= self.config.degraded_hysteresis:
                self._state = AIHealth.DEGRADED
        elif candidate == AIHealth.HEALTHY:
            self._good_runs += 1
            self._bad_runs = 0
            if self._state == AIHealth.UNKNOWN or self._good_runs >= self.config.healthy_hysteresis:
                self._state = AIHealth.HEALTHY
        else:
            self._bad_runs = self._good_runs = 0
            self._state = AIHealth.UNKNOWN
        confidence = min(1.0, len(verified) / self.config.minimum_samples) * coverage if reliable else 0.0
        return HealthAssessment(now, self._state, confidence, coverage, len(self._window), len(verified),
                                observed, reference_score, drift, drift_alert, tuple(dict.fromkeys(reasons)),
                                self.reference.policy_version, self.reference.artifact_digest)

    def _drift(self, items: Sequence[DecisionEvidence]) -> float | None:
        distances = []
        for item in items:
            ref = self.reference.by_difficulty.get(item.difficulty)
            if ref is None or len(item.observation) != len(ref.observation_mean):
                continue
            terms = [((value - mean) / max(std, 1e-6)) ** 2
                     for value, mean, std in zip(item.observation, ref.observation_mean, ref.observation_std)]
            distances.append(sqrt(sum(terms) / len(terms)) if terms else 0.0)
        return sum(distances) / len(distances) if distances else None


@dataclass(frozen=True)
class PolicyDecision:
    action: int
    source: str
    switched: bool
    trigger: dict | None


class HealthAwareController:
    """Select through local policies, then enforce the existing local mask."""

    def __init__(self, learned: Callable, fallback: Callable, mode: ResponseMode) -> None:
        self.learned, self.fallback, self.mode = learned, fallback, mode
        self._using_fallback = False

    def select(self, observation: tuple[float, ...], mask: tuple[bool, ...],
               assessment: HealthAssessment) -> PolicyDecision:
        degraded = assessment.state == AIHealth.DEGRADED
        switched = False
        trigger = None
        if degraded and self.mode == ResponseMode.ABSTAIN:
            action, source = 0, "abstain"
        elif degraded and self.mode == ResponseMode.CONSERVATIVE_FALLBACK:
            action, source = self.fallback(observation, mask), "fallback"
            switched = not self._using_fallback
            self._using_fallback = True
            if switched:
                trigger = assessment.to_dict()
        else:
            action, source = self.learned(observation, mask), "learned"
            self._using_fallback = False
        if not 0 <= action < len(mask) or not mask[action]:
            action, source = 0, "abstain"
        return PolicyDecision(action, source, switched, trigger)


def operational_health(*, host_alive: bool, process_alive: bool, dependency_available: bool | None,
                       partially_impaired: bool = False) -> OperationalHealth:
    if not host_alive or not process_alive:
        return OperationalHealth.FAILED
    if dependency_available is None or dependency_available is False:
        return OperationalHealth.ISOLATED
    return OperationalHealth.DEGRADED if partially_impaired else OperationalHealth.ACTIVE
