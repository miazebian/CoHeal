"""Conservative AI-health diagnosis with explicit evidence provenance.

An integrity mismatch is direct evidence that loaded weights differ from the
hash-verified artifact. A NOOP, rejected command, or low mission score alone
cannot establish parameter damage: infrastructure, stale state, and task
difficulty are plausible alternatives.
"""

from dataclasses import replace

import torch

from coheal.learning.health import (
    AIHealth, DecisionEvidence, EvidenceState, FrozenHealthReference,
    HealthAssessment, MonitorConfig, PolicyHealthMonitor,
)


def weights_match(model: torch.nn.Module, trusted: torch.nn.Module) -> bool:
    """Compare only local loaded tensors; this requires no simulator labels."""
    own, expected = model.state_dict(), trusted.state_dict()
    return own.keys() == expected.keys() and all(torch.equal(own[key], expected[key]) for key in own)


class ConservativeHealthMonitor:
    def __init__(self, reference: FrozenHealthReference,
                 config: MonitorConfig = MonitorConfig()) -> None:
        self.reference = reference
        self._behavior = PolicyHealthMonitor(reference, config)
        self.reset()

    def reset(self, instance_id: str | None = None) -> None:
        self._behavior.reset(instance_id)
        self._integrity_bad = 0
        self.assessment: HealthAssessment | None = None

    def observe(self, item: DecisionEvidence, *, integrity: bool | None) -> HealthAssessment:
        if integrity is False:
            self._integrity_bad += 1
        elif integrity is True:
            self._integrity_bad = 0
        # Behavioral confirmation is restricted to a fresh, locally observed
        # completed task. Missed opportunities and rejections stay ambiguous.
        supported = (item.outcome is EvidenceState.CONFIRMED and item.task_completed
                     and item.observation_valid
                     and item.observation_age <= self._behavior.config.maximum_observation_age)
        filtered = item if supported else replace(item, outcome=EvidenceState.UNKNOWN,
                                                    unnecessary_action=False, rejected=False,
                                                    recovery_progress=0., task_completed=False)
        base = self._behavior.observe(filtered)
        if self._integrity_bad >= 2:
            self.assessment = replace(base, state=AIHealth.DEGRADED, confidence=1.,
                                      evidence=("parameter_integrity_mismatch",))
        elif integrity is None:
            self.assessment = replace(base, state=AIHealth.UNKNOWN, confidence=0.,
                                      evidence=(*base.evidence, "integrity_unverified"))
        else:
            self.assessment = replace(base, state=(AIHealth.HEALTHY
                if base.state is AIHealth.HEALTHY else AIHealth.UNKNOWN),
                evidence=(*base.evidence, "parameter_integrity_verified"))
        return self.assessment
