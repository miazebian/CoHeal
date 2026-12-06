"""Measured cost profile: workers run in separate processes and report sane values."""

from pathlib import Path
import tempfile
import unittest

from coheal.scenarios.cost_profile import render_report, run_cost_profile

EXPERIMENT = Path(__file__).resolve().parents[1] / "artifacts" / "qmix-matra-stability"


@unittest.skipUnless(EXPERIMENT.exists(), "trained checkpoint artifact not present")
class CostProfileTests(unittest.TestCase):
    def test_short_profile_is_complete_and_labelled(self):
        with tempfile.TemporaryDirectory() as scratch:
            report = run_cost_profile(EXPERIMENT, Path(scratch), repetitions=2, seconds=0.05)
        cpu = report["cpu"]
        self.assertGreater(cpu["active_seconds_per_decision"]["mean"], 0)
        self.assertGreater(cpu["seed_seconds_per_tick"]["mean"], 0)
        self.assertGreater(cpu["ratio_active_over_seed"], 1)
        self.assertEqual(report["storage"]["serialized_policy_bytes"], 580418)
        self.assertGreater(report["activation"]["total_seconds"]["mean"], 0)
        self.assertIn("battery or radio energy", report["not_measured"])
        text = render_report(report)
        self.assertIn("Not energy", text)
        self.assertIn("UNDER-estimated", text)

    def test_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):
            run_cost_profile(EXPERIMENT, Path("."), repetitions=1)


if __name__ == "__main__":
    unittest.main()
