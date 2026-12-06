"""Step 2 learned baselines: mask modes, DAN network, case families, tiny end-to-end run."""

import tempfile
import unittest
from pathlib import Path

import torch

from coheal.learning.dan_network import DANAgentNetwork, entity_layout
from coheal.learning.environment import ROLES
from coheal.scenarios.learned_baselines import (LEARNED, RULES, BaselineSpec, baseline_split,
                                                case_tags, options, run_learned_baselines)


def _after_fault(case, mode, spec=BaselineSpec()):
    env = case.environment(**options(mode, spec))
    env.reset()
    while env.get_global_state(include_history=False)["time"] <= case.variant.failure_time:
        env.step({role: 0 for role in ROLES})
    return env


class LearnedBaselineTests(unittest.TestCase):
    def setUp(self):
        self.cases = baseline_split("train", 6, 20261128)
        self.gray = next(case for case in self.cases if case.name.endswith("gray_cooperation"))

    def test_families_and_gray_tag(self):
        families = [case.name.split("-", 2)[-1] for case in self.cases]
        self.assertEqual(families.count("gray_cooperation"), 3)
        tag = case_tags(self.gray)
        self.assertTrue(tag["recoverable"])
        self.assertTrue(tag["assigned_role_gray_failed"])

    def test_mask_modes_differ_only_where_designed(self):
        dependency = _after_fault(self.gray, "dependency").get_available_actions()["R1"]
        liveness = _after_fault(self.gray, "liveness").get_available_actions()["R1"]
        none = _after_fault(self.gray, "none").get_available_actions()["R1"]
        self.assertEqual(dependency, (True, False, False, False))   # R1 cannot act: blocked
        self.assertTrue(any(liveness[1:]))                            # liveness lets it try
        self.assertTrue(all(none))                                    # no feasibility mask
        # R2 is healthy: dependency and liveness masks agree.
        self.assertEqual(_after_fault(self.gray, "dependency").get_available_actions()["R2"],
                         _after_fault(self.gray, "liveness").get_available_actions()["R2"])

    def test_operational_feature_follows_health_model(self):
        self.assertEqual(_after_fault(self.gray, "dependency").get_observations()["R1"][0], -1.0)
        self.assertEqual(_after_fault(self.gray, "liveness").get_observations()["R1"][0], 1.0)
        strict = BaselineSpec(strict_operational=True)
        self.assertEqual(_after_fault(self.gray, "liveness", strict).get_observations()["R1"][0], -1.0)

    def test_dan_network_shapes_and_gradients(self):
        env = self.gray.environment(**options("liveness", BaselineSpec()))
        fixed, entities = entity_layout(tuple(env.observation_fields))
        self.assertEqual(len(entities), 5)
        net = DANAgentNetwork(tuple(env.observation_fields), 4, 2, 16)
        obs = torch.zeros(3, 2, len(env.observation_fields))
        values, memory = net(obs, torch.full((3, 2), -1), torch.tensor([[0, 1]] * 3), torch.zeros(3, 2, 16))
        self.assertEqual(values.shape, (3, 2, 4))
        values.sum().backward()
        self.assertIsNotNone(net.key.weight.grad)

    def test_framework_switch_removes_seeds_only_from_baselines(self):
        spec = BaselineSpec(framework=True)
        self.assertFalse(options("liveness", spec, "MATRA_ADAPTED")["seed_enabled"])
        self.assertFalse(options("none", spec, "QMIX")["seed_enabled"])
        self.assertTrue(options("dependency", spec, "COHEAL_QMIX")["seed_enabled"])
        self.assertTrue(options("liveness", BaselineSpec(), "MATRA_ADAPTED")["seed_enabled"])

    def test_unseen_family_is_hidden_from_training_and_validation_only(self):
        from coheal.scenarios.learned_baselines import suites
        splits = suites(BaselineSpec(train_exclude=("gray_cooperation",)))
        for name in ("train", "validation"):
            self.assertFalse(any("gray_cooperation" in case.name for case in splits[name]))
        self.assertTrue(any("gray_cooperation" in case.name for case in splits["development_eval"]))
        with self.assertRaises(ValueError):
            BaselineSpec(train_exclude=("not_a_family",))

    def test_fault_at_start_and_stale_claim_cost(self):
        from coheal.learning.qmix_runner import play
        case = next(case for case in baseline_split("development_eval", 6, 20261128, fault_at_start=True)
                    if case.name.endswith("gray_cooperation"))
        self.assertEqual(case.variant.failure_time, 0)
        def loss(mode, timeout):
            spec = BaselineSpec(fault_at_start=True, stale_claim_timeout=timeout)
            return play(case.environment(**options(mode, spec, None)), "rule", 101, include_trace=True)[1]
        instant, costly = loss("liveness", 0.0), loss("liveness", 4.0)
        self.assertTrue(any(event["kind"] == "stale_claim" for event in costly["events"]))
        self.assertGreater(costly["mission_loss"], instant["mission_loss"])
        # CoHeal's mask never issues the doomed command, so the timeout cannot hurt it.
        self.assertEqual(loss("dependency", 4.0)["mission_loss"], loss("dependency", 0.0)["mission_loss"])

    def test_tiny_run_has_every_arm(self):
        spec = BaselineSpec(train_cases=6, validation_cases=6, evaluation_cases=6, episodes=8,
                            seeds=(7,), validation_interval=4, bootstrap_replicates=200)
        with tempfile.TemporaryDirectory() as root:
            report = run_learned_baselines(spec, Path(root))
        arms = {row["arm"] for row in report["rows"]}
        self.assertEqual(arms, set(LEARNED) | set(RULES))
        self.assertIn("gray_assigned_role", report["summary"]["groups"])
        self.assertEqual(len(report["freeze"]["manifest_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
