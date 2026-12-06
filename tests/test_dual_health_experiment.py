"""Focused Phase 10A integration checks for local control and paired replay."""

from dataclasses import replace
from pathlib import Path
import unittest

from coheal.scenarios.dual_health_experiment import (
    ARMS, _episode, _reference, _selected, conditions,
)


EXPERIMENT = Path(__file__).resolve().parents[1] / "artifacts" / "qmix-matra-stability"


class DualHealthExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact, cls.config = _selected(EXPERIMENT)
        cls.reference = _reference(cls.artifact, cls.config, 7)

    def test_splits_and_condition_labels_are_predeclared(self):
        calibration = conditions("calibration", 7)
        validation = conditions("validation", 7)
        held = conditions("held_out", 7)
        self.assertEqual(10, len(held))
        self.assertEqual([item.name for item in calibration], [item.name for item in held])
        self.assertNotEqual(calibration[0].variant.failure_time, validation[0].variant.failure_time)
        self.assertNotEqual(validation[0].variant.failure_time, held[0].variant.failure_time)
        self.assertEqual("validation", self.reference.calibrated_split)
        self.assertEqual(self.artifact.digest, self.reference.artifact_digest)
        self.assertNotEqual(held[2].damage_style, held[-1].damage_style)

    def test_unavailable_role_noops_and_every_command_passes_local_mask(self):
        case = next(item for item in conditions("held_out", 7) if item.name == "r1_isolated")
        result = _episode(case, ARMS[3], self.artifact, self.config, 7,
                          reference=self.reference, keep_trace=True)
        self.assertTrue(all(row["actions"]["R1"] == 0 for row in result["trace"]
                            if row["observations"]["R1"][0] != 1))
        for row in result["trace"]:
            for role in ("R1", "R2"):
                self.assertTrue(row["masks"][role][row["actions"][role]])

    def test_parameter_damage_worsens_clean_counterfactual(self):
        case = next(item for item in conditions("held_out", 7) if item.name == "r1_policy_damage")
        clean = _episode(replace(case, damage_roles=()), ARMS[0], self.artifact, self.config, 7,
                         reference=self.reference)
        damaged = _episode(case, ARMS[0], self.artifact, self.config, 7,
                           reference=self.reference)
        self.assertGreater(damaged["mission_loss"], clean["mission_loss"])
        self.assertFalse(damaged["restored"])

    def test_paired_views_and_deterministic_replay(self):
        case = next(item for item in conditions("held_out", 7) if item.name == "r1_policy_damage")
        standard = _episode(case, ARMS[0], self.artifact, self.config, 7,
                            reference=self.reference, keep_trace=True)
        dual = _episode(case, ARMS[3], self.artifact, self.config, 7,
                        reference=self.reference, keep_trace=True)
        self.assertEqual(standard["trace"][0]["observations"], dual["trace"][0]["observations"])
        self.assertEqual(standard["trace"][0]["masks"], dual["trace"][0]["masks"])
        replay = _episode(case, ARMS[3], self.artifact, self.config, 7,
                          reference=self.reference, keep_trace=True)
        self.assertEqual(dual["mission_loss"], replay["mission_loss"])
        self.assertEqual([row["actions"] for row in dual["trace"]],
                         [row["actions"] for row in replay["trace"]])

    def test_oracle_is_labeled_and_deployed_arm_does_not_receive_labels(self):
        case = next(item for item in conditions("held_out", 7) if item.name == "r1_policy_damage")
        oracle = _episode(case, ARMS[4], self.artifact, self.config, 7,
                          reference=self.reference)
        deployed = _episode(case, ARMS[3], self.artifact, self.config, 7,
                            reference=self.reference)
        self.assertEqual(0, oracle["detections"]["R1"])
        self.assertNotIn("oracle_label", str(deployed["decision_sources"]))

    def test_fallback_outcomes_do_not_reclassify_corrupted_live_policy(self):
        case = next(item for item in conditions("held_out", 7) if item.name == "r1_policy_damage")
        result = _episode(case, ARMS[2], self.artifact, self.config, 7,
                          reference=self.reference, keep_trace=True)
        switched = [index for index, row in enumerate(result["trace"])
                    if row["sources"]["R1"] == "verified_alternative"]
        self.assertTrue(switched)
        self.assertTrue(all(row["health_before"]["R1"] == "DEGRADED"
                            for row in result["trace"][switched[0]:]))


if __name__ == "__main__":
    unittest.main()
