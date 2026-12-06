import json
import unittest

from coheal.scenarios.architecture_demo import POLICY_BYTES, run_architecture_comparison
from coheal.simulation.failover import DeploymentBudget


class ArchitectureComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_architecture_comparison()

    def test_paired_faults_and_reproducible_placement(self):
        self.assertEqual(self.report, run_architecture_comparison())
        json.dumps(self.report, allow_nan=False)
        common = set(self.report["budgets"][-1]["architectures"]["TWO_ACTIVE"]["cases"])
        for arm in self.report["budgets"][-1]["architectures"].values():
            self.assertEqual(common, set(arm["cases"]))

    def test_infeasible_budgets_and_shared_policy_size(self):
        low = self.report["budgets"][0]["architectures"]
        self.assertFalse(low["MAR_THREE_OPTIMIZED"]["feasible"])
        self.assertTrue(low["OPTIMIZED_SEEDS"]["feasible"])
        self.assertEqual(POLICY_BYTES, low["OPTIMIZED_SEEDS"]["cost"]["policy_storage_bytes"])
        high = self.report["budgets"][-1]["architectures"]
        self.assertEqual(2 * POLICY_BYTES, high["MAR_FOUR"]["cost"]["policy_storage_bytes"])
        self.assertEqual(2 * POLICY_BYTES, high["HYBRID"]["cost"]["policy_storage_bytes"])

    def test_active_takeover_and_seed_activation(self):
        arms = self.report["budgets"][-1]["architectures"]
        fault = "relay_isolates_roles"
        self.assertFalse(arms["TWO_ACTIVE"]["cases"][fault]["mission_restored"])
        self.assertTrue(arms["MAR_THREE_OPTIMIZED"]["cases"][fault]["mission_restored"])
        seed = arms["OPTIMIZED_SEEDS"]["cases"][fault]
        self.assertTrue(seed["mission_restored"])
        self.assertTrue(any(event["kind"] == "reconstruction" for event in seed["events"]))
        self.assertGreater(seed["bootstrap_time"], 0)

    def test_shared_loss_and_energy_limited_recovery(self):
        arms = self.report["budgets"][-1]["architectures"]
        for arm in arms.values():
            self.assertFalse(arm["cases"]["shared_state_loss"]["mission_restored"])
            self.assertFalse(arm["cases"]["structurally_unrecoverable"]["mission_restored"])
        self.assertTrue(arms["MAR_THREE_OPTIMIZED"]["cases"]["limited_energy"]["mission_restored"])
        self.assertFalse(arms["OPTIMIZED_SEEDS"]["cases"]["limited_energy"]["mission_restored"])

    def test_held_out_not_used_for_placement(self):
        first = run_architecture_comparison(budgets=(DeploymentBudget(5, POLICY_BYTES, 3),))
        second = run_architecture_comparison(budgets=(DeploymentBudget(5, POLICY_BYTES, 3),))
        self.assertEqual(first["budgets"][0]["architectures"]["MAR_THREE_OPTIMIZED"]["placement"],
                         second["budgets"][0]["architectures"]["MAR_THREE_OPTIMIZED"]["placement"])


if __name__ == "__main__":
    unittest.main()
