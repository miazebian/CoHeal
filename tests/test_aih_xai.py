"""AI-health and explainability machinery (PLAN-AIH-XAI.md). Uses DEVELOPMENT data only, never the reserved seed."""

import unittest
from pathlib import Path
from random import Random

import torch

from coheal.learning.observation import UNKNOWN
from coheal.scenarios import ai_health as ah
from coheal.scenarios import explainability as xa
from coheal.scenarios import stabilisation as st

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "step3b-stabilisation"


def _need(parent):
    if not (ROOT / f"{parent}-R" / "checkpoints" / "COHEAL_QMIX-Q3-seed7.pt").exists():
        raise unittest.SkipTest("Step 3b checkpoints not present")


class AIHealthTests(unittest.TestCase):
    def test_reserved_cases_use_the_reserved_seed_and_parent_generator(self):
        spec, cases = ah.reserved_cases("c1", 48)
        self.assertEqual(spec.scenario_seed, ah.RESERVED_SEED)
        self.assertNotIn(ah.RESERVED_SEED, st.SUITE_SEEDS.values())
        self.assertNotIn(ah.RESERVED_SEED, [seed for _, seed in st.HELDOUT.values()])
        self.assertEqual(len(cases), 48)

    def test_drift_monitor_flags_unseen_unknowns_and_out_of_range_values(self):
        reference = ah.drift_reference([(0.0, 1.0, UNKNOWN), (1.0, 1.0, .5), (.5, 1.0, UNKNOWN)])
        self.assertEqual(reference["theta"], 0.0)
        self.assertEqual(ah.drift(reference, (0.2, 1.0, UNKNOWN)), 0.0)
        self.assertAlmostEqual(ah.drift(reference, (UNKNOWN, 1.0, .5)), 1 / 3)      # never UNKNOWN before
        self.assertAlmostEqual(ah.drift(reference, (0.2, 0.0, .5)), 1 / 3)          # outside [1, 1]
        self.assertTrue(ah.alarm(reference, (0.2, 0.0, .5)))

    def test_weight_damage_changes_hash_and_health_aware_reload_restores_intact_outcome(self):
        _need("c1")
        network, opts, spec, splits = ah.load_policy(ROOT, "c1", 7)
        case = next(c for c in splits["validation"] if st.family(c) == "r1_lost")
        broken = ah.damaged(network, 1.0, 1)
        self.assertNotEqual(ah.weights_sha(broken), ah.weights_sha(network))
        self.assertEqual(ah.weights_sha(ah.damaged(network, 0.0, 1)), ah.weights_sha(network))
        intact = ah.episode(case.environment(**opts), network, spec.evaluation_seed, "RAW")
        healed = ah.episode(case.environment(**opts), broken, spec.evaluation_seed, "HEALTH_AWARE",
                            trusted=network, trusted_sha=ah.weights_sha(network))
        self.assertTrue(healed["integrity_alarm"])
        self.assertEqual(healed["mission_loss"], intact["mission_loss"])
        stored = st.unit_path(ROOT, "c1", "R", "COHEAL_QMIX", "Q3", 7)
        if stored.exists():   # the intact RAW arm reproduces the stored development evaluation
            dev = st.suite_splits("c1", spec)["development_eval"][0]
            import json
            expected = json.loads(stored.read_text(encoding="utf-8"))["evaluation"][dev.name]["mission_loss"]
            self.assertEqual(ah.episode(dev.environment(**opts), network, spec.evaluation_seed, "RAW")["mission_loss"],
                             expected)

    def test_always_rule_matches_the_dependency_rule_and_corruption_only_touches_the_policy_input(self):
        _need("c1")
        network, opts, spec, splits = ah.load_policy(ROOT, "c1", 7)
        rules = st.rule_results("c1", "R")["RULE_DEPENDENCY"]["validation"]
        for case in splits["validation"][:4]:
            result = ah.episode(case.environment(**opts), network, spec.evaluation_seed, "ALWAYS_RULE")
            self.assertEqual(result["mission_loss"], rules[case.name]["mission_loss"])
        rng = Random(3)
        corrupted = ah.corrupt(tuple(float(i) for i in range(1000)), .3, rng)
        self.assertTrue(250 < sum(v == UNKNOWN for v in corrupted) < 350)


class ExplainabilityTests(unittest.TestCase):
    def test_traces_name_the_failed_own_prerequisite_and_check_against_truth(self):
        _need("d")
        network, opts, spec, splits = ah.load_policy(ROOT, "d", 7)
        case = next(c for c in splits["validation"] if st.family(c) == "prereq_seen")
        traces, _, _ = xa.traced_episode(case.environment(**opts), network, spec.evaluation_seed)
        gray = case.variant.gray_role
        first = next(t for t in traces if t["role"] == gray)
        self.assertNotEqual(first["operational"], 1)
        self.assertIn(case.variant.gray_prerequisite, " ".join(first["unmet_prerequisites"]))
        verdicts = [c["verdict"] for t in traces for c in t["claims"]]
        self.assertNotIn("wrong", verdicts)
        self.assertIn("correct", verdicts)

    def test_shapley_is_additive_and_stable_and_spearman_is_correct(self):
        _need("d")
        network, opts, spec, splits = ah.load_policy(ROOT, "d", 7)
        _, candidates, _ = xa.traced_episode(splits["validation"][0].environment(**opts), network,
                                             spec.evaluation_seed, record_decisions=True)
        if not candidates:
            self.skipTest("no decision with two feasible actions in this case")
        cand = candidates[0]
        base = torch.zeros(len(cand["observation"]))
        phi = xa.shapley(network, cand, base, 30, 1)
        x = torch.tensor(cand["observation"], dtype=torch.float32)
        gap = float(xa.preference(network, x.unsqueeze(0), cand)[0] - xa.preference(network, base.unsqueeze(0), cand)[0])
        self.assertAlmostEqual(float(phi.sum()), gap, places=4)
        self.assertAlmostEqual(xa.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(xa.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)

    def test_clopper_pearson_interval(self):
        low, high = xa._clopper(0, 100)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.0362, places=3)
        low, high = xa._clopper(5, 10)
        self.assertAlmostEqual(low, 0.187, places=2)
        self.assertAlmostEqual(high, 0.813, places=2)


if __name__ == "__main__":
    unittest.main()
