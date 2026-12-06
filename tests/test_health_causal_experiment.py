import unittest

from coheal.scenarios.dual_health_experiment import evaluated_response
from coheal.scenarios.health_causal_experiment import ARMS, cases


class HealthCausalTests(unittest.TestCase):
    def test_cases_include_clean_damage_and_no_alternative(self):
        rows = {row.name: row for row in cases("held_out", 41)}
        self.assertFalse(rows["both_healthy"].damage_roles)
        self.assertEqual(rows["r1_policy_damage"].damage_roles, ("R1",))
        self.assertFalse(rows["no_authorized_alternative"].authorized)
        self.assertEqual(rows["observation_corruption"].observation_style, "task_up")

    def test_ablation_arms_are_distinct(self):
        names = [arm.name for arm in ARMS]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("operational_only", names)
        self.assertIn("oracle_diagnostic", names)
        self.assertIn("random_alarm_calibrated", names)

    def test_response_abstains_without_local_task_evidence(self):
        fields = ("role:operational", "task:D3:up", "quote:1:energy", "quote:1:seconds")
        action, reason = evaluated_response((1., -1., 0., 0.),
            (True, True, False, False), fields, 1, 1, "HEALTHY", 1.)
        self.assertEqual(action, 0)
        self.assertIn("unknown", reason)


if __name__ == "__main__":
    unittest.main()
