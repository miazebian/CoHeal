"""Step 3 GDRR-inspired baseline: controller placement physics, hierarchy, PPO, pairing guard."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from coheal.learning.environment import ROLES
from coheal.learning.gdrr_policy import (PPO, CentralController, HierarchicalPolicy, controller_status)
from coheal.learning.qmix_runner import play
from coheal.scenarios.gdrr_baseline import GDRR_ARMS, _episode, run_gdrr_baseline, save_gdrr_baseline
from coheal.scenarios.learned_baselines import (BaselineSpec, baseline_split, options,
                                                run_learned_baselines, save_learned_baselines)

SPEC = BaselineSpec(fault_at_start=True)


def _case(family):
    return next(case for case in baseline_split("development_eval", 6, 20261128, fault_at_start=True)
                if case.name.endswith(family))


class GDRRTests(unittest.TestCase):
    def test_controller_on_r1_is_down_while_r1_process_is_lost(self):
        env = _case("seed_coordination").environment(**options("liveness", SPEC, "GDRR_ON_R1"))
        env.reset()
        alive = []
        for _ in range(10):
            alive.append(controller_status(env, "R1")[0])
            self.assertTrue(controller_status(env, "immortal")[0])
            env.step({role: 0 for role in ROLES})
        self.assertFalse(alive[0])        # R1's process fails at t=0
        self.assertTrue(alive[-1])        # the Seed rebuilt R1 (and its controller) later

    def test_gray_failure_does_not_kill_the_controller(self):
        env = _case("gray_cooperation").environment(**options("liveness", SPEC, "GDRR_ON_R1"))
        env.reset()
        self.assertEqual(controller_status(env, "R1"), (True, (True, True)))

    def test_dead_controller_commands_nothing_and_records_no_decision(self):
        case = _case("seed_coordination")
        env = case.environment(**options("liveness", SPEC, "GDRR_ON_R1"))
        env.reset()
        controller = CentralController(HierarchicalPolicy(len(env.observation_fields)), "R1", sample=True)
        joint = controller(env.get_observations(), env.get_available_actions(), env)
        self.assertEqual(joint, {role: 0 for role in ROLES})
        self.assertEqual((controller.decisions, controller.forced_steps), ([], 1))

    def test_one_command_per_decision_and_only_legal_ones(self):
        env = _case("gray_cooperation").environment(**options("liveness", SPEC, "GDRR_IMMORTAL"))
        torch.manual_seed(3)
        controller = CentralController(HierarchicalPolicy(len(env.observation_fields)), "immortal",
                                       sample=True, generator=torch.Generator().manual_seed(3))
        metrics = play(env, "central", 101, central=controller, include_trace=True)[1]
        self.assertEqual(metrics["invalid_actions"], 0)
        for decision in metrics["decisions"]:
            self.assertLessEqual(sum(action > 0 for action in decision["actions"].values()), 1)

    def test_ppo_update_is_finite_and_changes_weights(self):
        env = _case("gray_cooperation").environment(**options("liveness", SPEC, "GDRR_IMMORTAL"))
        torch.manual_seed(5)
        network = HierarchicalPolicy(len(env.observation_fields))
        controller = CentralController(network, "immortal", sample=True,
                                       generator=torch.Generator().manual_seed(5))
        batch = _episode(env, controller) + _episode(env, controller)
        before = [p.detach().clone() for p in network.parameters()]
        PPO(network).update(batch)
        after = list(network.parameters())
        self.assertTrue(all(torch.isfinite(p).all() for p in after))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, after)))

    def test_tiny_end_to_end_and_pairing_guard(self):
        spec = BaselineSpec(train_cases=6, validation_cases=6, evaluation_cases=6, episodes=8, seeds=(7,),
                            validation_interval=4, bootstrap_replicates=200, fault_at_start=True)
        with tempfile.TemporaryDirectory() as root:
            reference, output = Path(root) / "ref", Path(root) / "gdrr"
            save_learned_baselines(run_learned_baselines(spec, reference), reference)
            report = run_gdrr_baseline(reference, output, episodes=4)
            save_gdrr_baseline(report, output)
            self.assertEqual({row["arm"] for row in report["rows"]}, set(GDRR_ARMS))
            contrasts = report["summary"]["groups"]["all"]["contrasts"]
            self.assertIn("COHEAL_QMIX-minus-GDRR_ON_R1|mission_loss", contrasts)
            self.assertTrue((output / "report.md").exists())
            raw = json.loads((reference / "spec.json").read_text())
            raw["scenario_seed"] += 1    # different cases: must refuse to pair
            (reference / "spec.json").write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                run_gdrr_baseline(reference, Path(root) / "other", episodes=4)


if __name__ == "__main__":
    unittest.main()
