"""Break-even arithmetic (Eqs. 46-48) on small synthetic input files."""

import json
from pathlib import Path
import tempfile
import unittest

from coheal.scenarios.break_even import (CATEGORIES, BreakEvenInputs, render_report,
                                         run_break_even)


def _write_inputs(root: Path, saved: float) -> BreakEvenInputs:
    seed, cost = root / "seed", root / "cost"
    seed.mkdir()
    cost.mkdir()
    comparison = {"mean_difference": saved, "ci95": [saved * .9, saved * 1.1], "n_systems": 10,
                  "system_wins_ties_losses": [0, 0, 10]}
    (seed / "summary.json").write_text(json.dumps({"summary": {"comparisons": {
        f"{category}|pooled": {"COHEAL_SEED-minus-MAR_OPTIMIZED|mission_loss": comparison}
        for category in CATEGORIES}}}))
    (cost / "summary.json").write_text(json.dumps({
        "cpu": {"active_seconds_per_decision": {"mean": 1e-3, "ci95": [.9e-3, 1.1e-3]},
                "seed_seconds_per_tick": {"mean": 1e-5, "ci95": [.9e-5, 1.1e-5]}},
        "memory": {"active_above_bare_bytes": 100 * 2 ** 20, "seed_above_bare_bytes": 2 ** 20},
        "activation": {"total_seconds": {"mean": 1.5}}}))
    return BreakEvenInputs(seed, cost)


class BreakEvenTests(unittest.TestCase):
    def test_break_even_matches_equation_48(self):
        with tempfile.TemporaryDirectory() as root:
            report = run_break_even(_write_inputs(Path(root), saved=2.0))
        delta_c = (1e-3 - 1e-5) * 10 * 3600            # extra CPU-s per hour at 10 Hz
        value = report["per_category"]["plane_loss"]["10.0"]["break_even_events_per_hour"]["0.1"]
        self.assertAlmostEqual(value["mean"], 0.1 * delta_c / 2.0)
        low, high = value["range"]
        self.assertLess(low, value["mean"])
        self.assertGreater(high, value["mean"])
        self.assertAlmostEqual(report["extra_memory_bytes_reserved"], 99 * 2 ** 20)
        self.assertIn("assumed", render_report(report))

    def test_no_saving_means_never_breaks_even(self):
        with tempfile.TemporaryDirectory() as root:
            report = run_break_even(_write_inputs(Path(root), saved=0.0))
        value = report["per_category"]["gray_pure"]["1.0"]["break_even_events_per_hour"]["1.0"]
        self.assertIsNone(value["mean"])


if __name__ == "__main__":
    unittest.main()
