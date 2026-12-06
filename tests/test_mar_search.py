import unittest

from coheal.scenarios.architecture_demo import _setup
from coheal.scenarios.mar_search import (
    SearchBudget, enumerate_faults, probe_role_flexibility, run_mar_search, summarize_search,
)


class MARSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_mar_search(seeds=(7,), sample_count=4)

    def test_dependency_derived_fault_enumeration(self):
        base, *_ = _setup()
        faults = enumerate_faults(base)
        self.assertEqual(len(faults), len({fault.scenario_id for fault in faults}))
        self.assertEqual(len(faults), self.result["universe_count"])
        self.assertIn("hosts_D2_D5", {fault.scenario_id for fault in faults})

    def test_splits_are_disjoint_and_selection_does_not_see_holdout(self):
        self.assertFalse(set(self.result["validation"]) & set(self.result["held_out"]))
        placements = {(row["architecture"], tuple(row["placement"]))
                      for row in self.result["rows"] if row["seed"] == 7
                      and row["budget"]["credits"] == 5 and row["feasible"]
                      and row["architecture"] == "MAR_3"}
        self.assertEqual(len(placements), 1)
        self.assertEqual(self.result, run_mar_search(seeds=(7,), sample_count=4))

    def test_budget_admission_and_infeasible_rows_are_explicit(self):
        tight = SearchBudget(3, 4096, .5, 1, .05, 64)
        rows = [row for row in self.result["rows"] if row["budget"] == tight.__dict__]
        self.assertTrue(any(row["architecture"] == "MAR_3" and not row["feasible"] for row in rows))
        self.assertTrue(any(row["architecture"] == "SEED" and row["feasible"] for row in rows))
        self.assertTrue(all(row["scenario"] is not None for row in rows))

    def test_cold_standby_and_seed_match_under_same_host(self):
        rows = self.result["rows"]
        matched = {}
        for row in rows:
            if row["architecture"] in ("COLD", "SEED") and row["feasible"]:
                key = (row["split"], row["scenario"], row["budget"]["credits"])
                matched.setdefault(key, {})[row["architecture"]] = row
        examples = [pair for pair in matched.values() if len(pair) == 2 and
                    pair["COLD"]["placement"][0][-1] == pair["SEED"]["placement"][0][-1]]
        self.assertTrue(examples)
        self.assertTrue(all(pair["COLD"]["outcome"]["mission_loss"] ==
                            pair["SEED"]["outcome"]["mission_loss"] for pair in examples))
        self.assertGreater(summarize_search(self.result)["counts"]["cold_matches_seed_loss"], 0)

    def test_one_seed_and_cold_host_conditionally_support_both_roles(self):
        result = probe_role_flexibility()
        self.assertEqual(result["storage_required_bytes"], 8192)
        for role in ("R1", "R2"):
            self.assertTrue(result["cases"][role]["seed_reconstructed"])
            self.assertTrue(result["cases"][role]["cold_activated"])
            self.assertNotEqual(result["cases"][role]["seed_authorized_instance"],
                                result["cases"][role]["cold_authorized_instance"])

    def test_outcome_contrasts_are_explicitly_diagnostic(self):
        self.assertFalse(self.result["comparison_validity"]["fully_delivered_local_information"])
        summary = summarize_search(self.result)
        self.assertEqual(summary["rankable_architectural_pairs"], 0)
        self.assertTrue(summary["expected_loss_sensitivity"])


if __name__ == "__main__":
    unittest.main()
