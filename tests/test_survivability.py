import unittest
from dataclasses import replace

from coheal.core.dependencies import operationally_available
from coheal.placement.survivability import evaluate_placement
from coheal.scenarios.placement_demo import make_placement_case
from coheal.simulation.actions import apply_action
from coheal.simulation.failures import FailureScenario, apply_failure


class SurvivabilityTests(unittest.TestCase):
    def setUp(self):
        self.base, self.seeds, self.family, self.stress, self.actions = make_placement_case()

    def study(self, family=None, base=None, seeds=None):
        return evaluate_placement(self.base if base is None else base,
                                  self.seeds if seeds is None else seeds,
                                  self.family if family is None else family, self.actions)

    def test_computed_matrix_and_joint_fixed_placement(self):
        study = self.study()
        matrix = study.matrix()
        self.assertEqual(matrix["S2"], dict(zip(
            (fault.scenario_id for fault in self.family), (1, 0, 1, 0, 0, 1)
        )))
        self.assertEqual(matrix["S5"], dict(zip(
            (fault.scenario_id for fault in self.family), (1, 1, 0, 0, 0, 1)
        )))
        self.assertTrue(study.exact.feasible)
        self.assertEqual(study.exact.selected, ("S2", "S5"))
        self.assertEqual(study.exact.total_cost, 5)
        self.assertTrue(study.greedy.feasible)
        self.assertEqual(study.greedy.total_cost, 5)
        self.assertFalse(self.study(seeds=(self.seeds[1],)).exact.feasible)
        self.assertEqual(study.scenarios[2].ars(("S5",)), 0)
        self.assertEqual(study.scenarios[2].ars(study.exact.selected), 1)

    def test_host_choice_uses_surviving_alternative_after_correlated_fault(self):
        case = self.study().scenarios[1]
        d2, d5 = [pair for pair in case.pairs if pair.seed_id == "S5"]
        self.assertEqual((d2.host, d2.bootstrap_feasible, d2.actionable), ("D2", 0, 0))
        self.assertEqual((d5.host, d5.bootstrap_feasible, d5.actionable), ("D5", 1, 1))
        self.assertIn("replacement_host_unavailable", {item.code for item in d2.bootstrap_blockers})
        failed = apply_failure(self.base, case.failure)
        replacement = apply_action(failed, d5.bootstrap).state
        self.assertEqual(set(replacement.instances), {"R1"})
        self.assertEqual(replacement.command_owners["R1"], d5.bootstrap.instance_id)
        self.assertFalse(replacement.service_up(self.actions[0].task_id))

    def test_shared_dependency_loss_and_missing_authority_make_expanded_family_impossible(self):
        study = self.study(self.family + self.stress)
        for plan in (study.exact, study.greedy):
            self.assertFalse(plan.feasible)
            self.assertIsNone(plan.total_cost)
            self.assertEqual(plan.uncoverable, ("no_authority", "shared_state_loss"))
        for case, blocker in zip(study.scenarios[-2:], ("seed_unavailable", "bootstrap_authority_missing")):
            self.assertTrue(case.requires_reconstruction)
            self.assertEqual(case.ars(("S2", "S5")), 0)
            self.assertTrue(all(blocker in {item.code for item in pair.bootstrap_blockers}
                                for pair in case.pairs))

    def test_isolated_seed_and_missing_pending_task_are_outside_obligation(self):
        isolated = apply_failure(self.base, self.family[3])
        self.assertTrue(isolated.network.is_operational("D5"))
        self.assertFalse(operationally_available(isolated.seeds["S5"], isolated.network))
        self.assertTrue(operationally_available(isolated.instances["R1"].role, isolated.network))
        for case in self.study().scenarios[3:5]:
            self.assertFalse(case.requires_reconstruction)
        self.assertEqual(self.study().scenarios[5].ars(("S2", "S5")), 1)

    def test_bootstrap_debit_can_leave_no_immediate_executable_action(self):
        base = replace(self.base, budgets={("D2", "energy"): 1, ("D5", "energy"): 1})
        # In the correlated case the other UAV cannot act as a relay either.
        case = self.study((self.family[1],), base=base).scenarios[0]
        pair = next(pair for pair in case.pairs if pair.seed_id == "S5" and pair.host == "D5")
        self.assertEqual((pair.bootstrap_feasible, pair.actionable), (1, 0))
        self.assertTrue(any(item.code == "relay_energy_insufficient"
                            for check in pair.critical_actions for item in check.blockers))
        empty = replace(base, budgets={})
        case = self.study((self.family[1],), base=empty).scenarios[0]
        pair = next(pair for pair in case.pairs if pair.seed_id == "S5" and pair.host == "D5")
        self.assertEqual(pair.bootstrap_feasible, 0)
        self.assertTrue(any(item.code == "bootstrap_energy_insufficient" and item.unknown
                            for item in pair.bootstrap_blockers))

    def test_fault_kinds_and_original_state_are_preserved(self):
        before = self.base.signature()
        task = self.actions[0].task_id
        fault = FailureScenario("mixed", failed_uavs=frozenset({"D3"}),
                                failed_links=frozenset({("D4", "D5")}),
                                unavailable_resources=frozenset({"mission_state"}),
                                failed_services=frozenset({task}))
        failed = apply_failure(self.base, fault)
        self.assertEqual(failed.permanently_failed, {"D3"})
        self.assertTrue(failed.network.is_operational("D4"))
        self.assertFalse(failed.network.resources["mission_state"].operational)
        self.assertIsNone(failed.services[task].provider)
        self.assertNotIn(self.actions[0].links[0], failed.physical_links)
        self.study()
        self.assertEqual(self.base.signature(), before)
        self.assertTrue(self.base.service_up(task))
        with self.assertRaises(ValueError):
            apply_failure(self.base, replace(fault, failed_roles=frozenset({"unknown"})))
