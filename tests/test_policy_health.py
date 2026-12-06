import unittest

from coheal.learning.health import (
    AIHealth, DecisionEvidence, DifficultyReference, EvidenceState, FrozenHealthReference,
    HealthAwareController, MonitorConfig, OperationalHealth, PolicyHealthMonitor, ResponseMode,
    operational_health,
)
from coheal.learning.policies import rule_based_action


def reference(score=.8):
    return FrozenHealthReference("capacity-seed7-episode256", "abc123", "validation", {
        "easy": DifficultyReference(score, .1, (0., 0.), (1., 1.), 20),
        "hard": DifficultyReference(.2, .2, (2., 2.), (1., 1.), 20),
    })


def evidence(time, *, score=1., difficulty="easy", valid=True, age=0.,
             outcome=EvidenceState.CONFIRMED, observation=(0., 0.), rejected=False):
    return DecisionEvidence(time, observation, valid, age, outcome,
                            task_completed=score == 1, recovery_progress=max(score, 0),
                            rejected=rejected, difficulty=difficulty)


class PolicyHealthTests(unittest.TestCase):
    def config(self, **changes):
        values = dict(window_size=4, minimum_samples=2, degraded_hysteresis=1,
                      healthy_hysteresis=1, degradation_margin=.25)
        values.update(changes)
        return MonitorConfig(**values)

    def test_operational_and_ai_health_are_independent(self):
        self.assertEqual(OperationalHealth.ISOLATED,
                         operational_health(host_alive=True, process_alive=True,
                                            dependency_available=None))
        monitor = PolicyHealthMonitor(reference(), self.config())
        self.assertEqual(AIHealth.UNKNOWN, monitor.observe(evidence(0)).state)
        self.assertEqual(AIHealth.HEALTHY, monitor.observe(evidence(1)).state)

    def test_insufficient_unverified_or_stale_evidence_is_unknown(self):
        monitor = PolicyHealthMonitor(reference(), self.config())
        monitor.observe(evidence(0, outcome=EvidenceState.UNKNOWN))
        result = monitor.observe(evidence(1, age=3))
        self.assertEqual(AIHealth.UNKNOWN, result.state)
        self.assertIn("insufficient_verified_samples", result.evidence)
        self.assertIn("insufficient_observation_coverage", result.evidence)

    def test_difficult_valid_outcomes_use_difficulty_reference(self):
        monitor = PolicyHealthMonitor(reference(), self.config())
        monitor.observe(evidence(0, score=.2, difficulty="hard", observation=(2., 2.)))
        result = monitor.observe(evidence(1, score=.2, difficulty="hard", observation=(2., 2.)))
        self.assertEqual(AIHealth.HEALTHY, result.state)

    def test_verified_degradation_and_hysteresis(self):
        monitor = PolicyHealthMonitor(reference(), self.config(degraded_hysteresis=2))
        monitor.observe(evidence(0, score=0))
        first = monitor.observe(evidence(1, score=0))
        self.assertEqual(AIHealth.UNKNOWN, first.state)
        second = monitor.observe(evidence(2, score=0))
        self.assertEqual(AIHealth.DEGRADED, second.state)

    def test_drift_is_alert_not_automatic_degradation(self):
        monitor = PolicyHealthMonitor(reference(), self.config(drift_threshold=1))
        monitor.observe(evidence(0, observation=(5., 5.)))
        result = monitor.observe(evidence(1, observation=(5., 5.)))
        self.assertTrue(result.drift_alert)
        self.assertEqual(AIHealth.HEALTHY, result.state)

    def test_unknown_difficulty_fails_closed_to_unknown(self):
        monitor = PolicyHealthMonitor(reference(), self.config())
        monitor.observe(evidence(0, difficulty="unseen"))
        result = monitor.observe(evidence(1, difficulty="unseen"))
        self.assertEqual(AIHealth.UNKNOWN, result.state)

    def test_fallback_and_abstention_respect_authority_mask(self):
        degraded = PolicyHealthMonitor(reference(), self.config())
        degraded.observe(evidence(0, score=0))
        status = degraded.observe(evidence(1, score=0))
        learned = lambda observation, mask: 3
        fallback = HealthAwareController(learned, rule_based_action,
                                         ResponseMode.CONSERVATIVE_FALLBACK)
        selected = fallback.select((0.,), (True, False, True, False), status)
        self.assertEqual((2, "fallback", True), (selected.action, selected.source, selected.switched))
        self.assertIsNotNone(selected.trigger)
        unauthorized = fallback.select((0.,), (True, False, False, False), status)
        self.assertEqual(0, unauthorized.action)
        abstain = HealthAwareController(learned, rule_based_action, ResponseMode.ABSTAIN)
        self.assertEqual(0, abstain.select((0.,), (True, True, True, True), status).action)

    def test_monitor_only_does_not_change_decision(self):
        monitor = PolicyHealthMonitor(reference(), self.config())
        monitor.observe(evidence(0, score=0))
        status = monitor.observe(evidence(1, score=0))
        controller = HealthAwareController(lambda o, m: 1, rule_based_action,
                                           ResponseMode.MONITOR_ONLY)
        self.assertEqual((1, "learned"), (controller.select((0.,), (True,) * 4, status).action,
                                          controller.select((0.,), (True,) * 4, status).source))

    def test_reconstruction_reset_does_not_copy_health_window(self):
        monitor = PolicyHealthMonitor(reference(), self.config())
        monitor.observe(evidence(0, score=0))
        monitor.observe(evidence(1, score=0))
        self.assertEqual(AIHealth.DEGRADED, monitor.assessment.state)
        monitor.reset("R1-replacement")
        self.assertIsNone(monitor.assessment)
        result = monitor.observe(evidence(2))
        self.assertEqual(AIHealth.UNKNOWN, result.state)
        self.assertEqual("R1-replacement", monitor.instance_id)


if __name__ == "__main__":
    unittest.main()
