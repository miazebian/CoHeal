"""Conservative diagnosis distinguishes integrity from ambiguous behavior."""

import unittest

from coheal.learning.conservative_health import ConservativeHealthMonitor
from coheal.learning.health import (
    AIHealth, DecisionEvidence, DifficultyReference, EvidenceState, FrozenHealthReference,
    MonitorConfig,
)


class ConservativeHealthTests(unittest.TestCase):
    def make(self):
        reference = FrozenHealthReference("v", "digest", "validation", {
            "ordinary": DifficultyReference(.8, .1, (0.,), (1.,), 10)})
        return ConservativeHealthMonitor(reference, MonitorConfig(
            window_size=4, minimum_samples=2, degraded_hysteresis=2))

    def evidence(self, time, **changes):
        values = dict(timestamp=time, observation=(0.,), observation_valid=True,
                      observation_age=0, outcome=EvidenceState.CONFIRMED,
                      difficulty="ordinary", unnecessary_action=True)
        return DecisionEvidence(**{**values, **changes})

    def test_noop_and_rejection_are_ambiguous(self):
        monitor = self.make()
        for index in range(4):
            result = monitor.observe(self.evidence(index, rejected=index % 2 == 0), integrity=True)
        self.assertEqual(AIHealth.UNKNOWN, result.state)
        self.assertIn("parameter_integrity_verified", result.evidence)

    def test_verified_integrity_mismatch_requires_two_observations(self):
        monitor = self.make()
        first = monitor.observe(self.evidence(0), integrity=False)
        second = monitor.observe(self.evidence(1), integrity=False)
        self.assertEqual(AIHealth.UNKNOWN, first.state)
        self.assertEqual(AIHealth.DEGRADED, second.state)
        self.assertIn("parameter_integrity_mismatch", second.evidence)
        reset = monitor.observe(self.evidence(2), integrity=True)
        self.assertEqual(AIHealth.UNKNOWN, reset.state)

    def test_missing_integrity_fails_to_unknown(self):
        monitor = self.make()
        result = monitor.observe(self.evidence(0, task_completed=True,
                                               unnecessary_action=False), integrity=None)
        self.assertEqual(AIHealth.UNKNOWN, result.state)


if __name__ == "__main__":
    unittest.main()
