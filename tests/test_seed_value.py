"""Step 0: Seed value runner invariants."""

import unittest

from coheal.core.dependencies import operationally_available
from coheal.scenarios.correlated_resilience import evaluate_case, generate_system
from coheal.scenarios.gray_failure_gate import gate_manifest
from coheal.scenarios.seed_value import (SEED_ARMS, SeedSpec, budget_profiles,
    plane_loss_faults, run_seed_value)
from coheal.simulation.failures import apply_failure


class SeedValueTests(unittest.TestCase):
    def setUp(self):
        self.spec = SeedSpec(sizes=(12,), development_per_cell=1, validation_per_cell=1,
                             include_stochastic=False, bootstrap_replicates=200)
        self.generator = self.spec.gate().generator()
        self.system = generate_system(gate_manifest(self.spec.gate())["development"][0],
                                      self.generator)

    def test_plane_loss_disables_both_original_roles(self):
        faults = plane_loss_faults(self.system)
        self.assertEqual(len(faults), 9)
        for fault, _ in faults:
            failed = apply_failure(self.system.state, fault)
            self.assertFalse(any(operationally_available(item.role, failed.network)
                                 for item in failed.instances.values()))

    def test_seed_rebuilds_an_operational_agent_after_host_loss(self):
        fault = next(fault for fault, details in plane_loss_faults(self.system)
                     if details["function"] == "R1-host/R2-host")
        none = evaluate_case(self.system, fault, "COHEAL_TWO", self.generator)["outcome"]
        seed = evaluate_case(self.system, fault, "COHEAL_SEED", self.generator)["outcome"]
        self.assertFalse(none["restored"])
        self.assertEqual(seed["operational_roles_post_fault"], 0)
        self.assertGreaterEqual(seed["operational_roles_at_horizon"], 1)
        self.assertLess(seed["mission_loss"], none["mission_loss"])

    def test_tight_budgets_report_infeasible_without_outcome(self):
        tight = budget_profiles(self.generator)["cpu_tight"]
        fault = plane_loss_faults(self.system)[0][0]
        result = evaluate_case(self.system, fault, "MAR_OPTIMIZED", tight)
        self.assertFalse(result["feasible_budget"])
        self.assertIsNone(result["outcome"])
        self.assertTrue(evaluate_case(self.system, fault, "COHEAL_SEED", tight)["feasible_budget"])

    def test_small_run_is_complete_and_seed_equals_cold(self):
        report = run_seed_value(self.spec)
        arms = report["summary"]["arms"]["plane_loss|pooled"]
        self.assertEqual({arm: value["fault_rows"] for arm, value in arms.items()},
                         {arm: 4 * 9 for arm in SEED_ARMS})
        self.assertEqual(arms["COHEAL_SEED"]["mission_loss_mean"],
                         arms["COHEAL_COLD"]["mission_loss_mean"])
        self.assertEqual(len(report["freeze"]["manifest_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
