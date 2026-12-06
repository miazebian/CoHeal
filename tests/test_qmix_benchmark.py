import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Install the qmix extra for benchmark tests") from None

from coheal.learning.environment import RewardWeights
from coheal.learning.qmix import QMIXConfig
from coheal.learning.qmix_validation import run_validation
from coheal.scenarios.qmix_scenarios import scenario_split


class PricedRouteTests(unittest.TestCase):
    def setUp(self):
        self.scarce = scenario_split("held_out", 6, 23, benchmark=True)[3]

    def finish(self, first):
        env = self.scarce.environment(RewardWeights(outage=.5))
        self.assertTrue(all(mask[1] for mask in env.get_available_actions().values()))
        env.step(first)
        done = False
        while not done:
            mask = env.get_available_actions()
            _, _, done, _ = env.step({"R1": 0, "R2": 2 if mask["R2"][2] else 0})
        return env.get_global_state()

    def test_physical_route_tradeoff_and_scarce_energy_order(self):
        fast = self.finish({"R1": 1, "R2": 0})
        slow = self.finish({"R1": 0, "R2": 1})
        self.assertEqual(fast["snapshot"].budgets["D5", "energy"], 0)
        first, second = [next(event for event in state["events"] if event["kind"] == "completed")
                         for state in (fast, slow)]
        self.assertEqual((first["time"], first["energy"], first["bytes"]), (.5, 1, 64))
        self.assertEqual((second["time"], second["energy"], second["bytes"]), (3, 0, 16))
        self.assertGreater(fast["mission_loss"], slow["mission_loss"])
        route = next(link for link in slow["snapshot"].network.links
                     if (link.source, link.target) == ("D2", "D5"))
        self.assertIn(route, slow["snapshot"].physical_links)
        self.assertEqual(slow["trajectory"][-1]["mission_availability"], 1)
        self.assertEqual(fast["trajectory"][-1]["mission_availability"], .25)

    def test_reward_cost_commits_at_fractional_completion(self):
        env = self.scarce.environment(RewardWeights(outage=.5))
        env.step({"R1": 0, "R2": 1})
        env.step({"R1": 0, "R2": 0})
        env.step({"R1": 0, "R2": 0})
        rows = env.get_global_state()["trajectory"]
        self.assertEqual([row["reward_components"]["communication"] for row in rows], [0, 0, -.125])
        self.assertEqual([row["outage_seconds"] for row in rows], [0, .375, .75])

    def test_sweep_keeps_training_and_evaluation_separate(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "run"
            report = run_validation(root, seeds=(5,), episodes=3, diversity=3, scenario_seed=23,
                                    config=QMIXConfig(batch_size=2), reference_weights=RewardWeights(outage=.5),
                                    outage_weights=(0, .1), benchmark=True, validation_interval=2)
            for arm in ("outage-0", "outage-0.1"):
                directory = root / arm / "seed-5"
                config = json.loads((directory / "config.json").read_text())
                held = json.loads((directory / "held-out.json").read_text())["scenarios"]
                self.assertTrue(all(name.startswith("train-") for name in config["training_scenarios"]))
                self.assertTrue(all(name.startswith("held_out-") for name in held))
                self.assertEqual(report["individual"][arm]["5"]["updates"], 2)
                failed = held["held_out-002"]["qmix"]
                self.assertIsNone(failed["recovery_time_seconds"])
                self.assertGreater(failed["horizon_capped_recovery_seconds"], 0)
