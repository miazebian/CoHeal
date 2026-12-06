import unittest

from coheal.placement.coverage import exact_placement, greedy_placement


class PlacementTests(unittest.TestCase):
    def test_exact_cover_finds_cheapest_nontrivial_solution(self):
        costs = {"D1": 5.0, "D2": 2.0, "D5": 2.0}
        coverage = {"D1": {"F1", "F2"}, "D2": {"F1"}, "D5": {"F2"}}
        result = exact_placement(costs, coverage, {"F1", "F2"})
        self.assertIsNotNone(result)
        self.assertEqual(result.selected, ("D2", "D5"))
        self.assertEqual(result.total_cost, 4.0)

    def test_greedy_cover_returns_feasible_cover(self):
        costs = {"D1": 5.0, "D2": 2.0, "D5": 2.0}
        coverage = {"D1": {"F1", "F2"}, "D2": {"F1"}, "D5": {"F2"}}
        result = greedy_placement(costs, coverage, {"F1", "F2"})
        self.assertIsNotNone(result)
        self.assertEqual(result.covered_scenarios, frozenset({"F1", "F2"}))
        self.assertEqual(result.total_cost, 4.0)

    def test_uncoverable_failure_is_infeasible(self):
        costs = {"D5": 1.0}
        coverage = {"D5": {"F1"}}
        self.assertIsNone(exact_placement(costs, coverage, {"F1", "F2"}))
        self.assertIsNone(greedy_placement(costs, coverage, {"F1", "F2"}))

    def test_bad_cost_rejected(self):
        with self.assertRaises(ValueError):
            exact_placement({"D5": 0.0}, {"D5": {"F1"}}, {"F1"})


if __name__ == "__main__":
    unittest.main()
