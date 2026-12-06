"""Experiment P (Seed placement) tests. Development systems only; no held-out seed is touched."""
import unittest
from random import Random

from coheal.placement.coverage import exact_placement
from coheal.scenarios import correlated_resilience as cr
from coheal.scenarios import seed_placement as sp


class SolverTests(unittest.TestCase):
    def test_ilp_matches_exhaustive_optimum(self):
        rng = Random(5)
        for _ in range(40):
            seeds = [f"S{i}" for i in range(rng.randint(2, 8))]
            scenarios = {f"F{j}" for j in range(rng.randint(1, 7))}
            costs = {s: float(rng.choice((1, 2, 3))) for s in seeds}
            coverage = {s: {f for f in scenarios if rng.random() < 0.4} for s in seeds}
            brute = exact_placement(costs, coverage, scenarios)
            ilp = sp.solve_exact(costs, coverage, scenarios)
            if brute is None:
                self.assertIsNone(ilp)
            else:
                self.assertIsNotNone(ilp)
                self.assertAlmostEqual(ilp[1], brute.total_cost)
                self.assertTrue(scenarios <= set().union(*(coverage[s] for s in ilp[0])))


class PlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = sp.PSpec(sizes=(12,), systems_per_cell=1)
        cls.spec = spec
        cls.system = sp.build_system(sp.manifest(spec)[0])
        cls.placement = sp.place(cls.system)

    def test_exact_and_greedy_cover_every_coverable_design_obligation(self):
        self.assertEqual(self.placement["design_coverage"]["EXACT"], 1.0)
        self.assertEqual(self.placement["design_coverage"]["GREEDY"], 1.0)
        self.assertLessEqual(self.placement["cost"]["EXACT"], self.placement["cost"]["GREEDY"])

    def test_random_draws_match_exact_seed_count(self):
        k = max(1, len(self.placement["placements"]["EXACT"]))
        self.assertTrue(all(len(draw) == k for draw in self.placement["random_draws"]))
        self.assertTrue(all(set(draw) <= set(self.system.eligible) for draw in self.placement["random_draws"]))

    def test_no_seed_never_rebuilds(self):
        for index in range(self.spec.faults_per_level):
            fault, _ = sp.sample_fault(self.system, self.spec, 1.0, index)
            self.assertFalse(sp.run_seed_arm(self.system, fault, ())["rebuilt"])

    def test_single_seed_matches_phase11a_seed_arm(self):
        """With one Seed whose host survives, the new evaluator reproduces the existing COHEAL_SEED path."""
        host = self.system.base.candidates[0]
        variant = self.system.base.__class__(**{**self.system.base.__dict__, "candidates": (host,)})
        checked = 0
        for rho in self.spec.correlations:
            for index in range(self.spec.faults_per_level):
                fault, details = sp.sample_fault(self.system, self.spec, rho, index)
                if host in details["failed_uavs"]:
                    continue
                ours = sp.run_seed_arm(self.system, fault, (host,))
                old = cr.evaluate_case(variant, fault, "COHEAL_SEED", cr.GeneratorSpec(),
                                       placement_policy={"active_index": 0, "standby_index": 0})
                self.assertAlmostEqual(ours["mission_loss"], old["outcome"]["mission_loss"])
                checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
