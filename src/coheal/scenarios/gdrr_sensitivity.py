"""Step 3b disclosed sensitivity (PLAN.md, "Deviation 3"): GDRR P2 trained with 2x episodes.

Report code only. It reads finished training units and never trains. The question it answers is
whether the P2 seeds that collapsed to the fixed policy at 1200 episodes escape with 2400. The
comparison is descriptive (5 seeds per arm). It does NOT reselect the Stage-1 config: GDRR stays on
P0 whatever this shows.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median

from coheal.scenarios import stabilisation as st

ARMS = ("GDRR_IMMORTAL", "GDRR_ON_R1")
CONFIG = "P2"
REFERENCE = "P0"
EPISODES = 2 * 1200


def _unit(root: Path, arm: str, config: str, seed: int) -> dict | None:
    path = st.unit_path(root, "base", "R", arm, config, seed)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _row(unit: dict, rule_validation: dict, level: float) -> dict:
    selected = unit["selected_validation"]
    improving = bool(unit["previous5_worst_family_mean"]
                     and unit["last5_worst_family_mean"] < .9 * unit["previous5_worst_family_mean"])
    return {"episodes": unit["history"][-1]["episode"],
            "last5_worst_family_mean": unit["last5_worst_family_mean"],
            "selected_episode": unit["selected_episode"],
            "selected_worst_family": selected["worst_family_loss"],
            "within_rule_level": selected["worst_family_loss"] <= level + st.WITHIN + 1e-9,
            "collapsed": bool(st.collapsed(selected["families"], rule_validation)),
            "still_improving": improving,
            "development_loss": mean(m["mission_loss"] for m in unit["evaluation"].values()),
            "optimizer_updates": unit["optimizer_updates"],
            "training_seconds": unit["training_seconds"]}


def compare(base_root: Path, sensitivity_root: Path, seeds=st.STAGE1_SEEDS) -> dict:
    """Per arm and seed: P0 (1200, the chosen config), P2 (1200) and P2 (2400), same seeds and cases."""
    rule_validation, _ = st._rule_families(base_root, "base", "R", "validation")
    level = max(v["loss"] for v in rule_validation.values())
    out = {"rule_level_validation": level, "seeds": list(seeds), "arms": {}}
    for arm in ARMS:
        runs = {"P0 x1": {s: _unit(base_root, arm, REFERENCE, s) for s in seeds},
                "P2 x1": {s: _unit(base_root, arm, CONFIG, s) for s in seeds},
                "P2 x2": {s: _unit(sensitivity_root, arm, CONFIG, s) for s in seeds}}
        arm_out = {}
        for name, units in runs.items():
            missing = sorted(s for s, u in units.items() if u is None)
            rows = {s: _row(u, rule_validation, level) for s, u in units.items() if u is not None}
            scores = [r["last5_worst_family_mean"] for r in rows.values()]
            arm_out[name] = {"complete": not missing, "missing_seeds": missing, "per_seed": rows,
                             "score": mean(scores) if scores else None,
                             "median": median(scores) if scores else None,
                             "collapses": sum(r["collapsed"] for r in rows.values()),
                             "within_rule_level": sum(r["within_rule_level"] for r in rows.values()),
                             "fixed_policy_seeds": sorted(s for s, r in rows.items()
                                                          if r["last5_worst_family_mean"] >= 10.5 - 1e-9)}
        out["arms"][arm] = arm_out
    return out


def render(report: dict) -> str:
    lines = ["# Step 3b disclosed sensitivity: GDRR P2 with 2x episodes (SYNTHETIC; validation data)", "",
             "Suite `base`, setting R, Stage-1 seeds " + ", ".join(map(str, report["seeds"])) + ". "
             "P2 x2 = P2 trained for 2400 episodes instead of 1200, same seeds, cases and config. Its "
             "learning-rate decay and entropy schedule are stretched over 2400 episodes, so it differs from P2 x1 "
             "in schedule as well as length. **This is a sensitivity check, disclosed; it does not change the "
             "chosen config (GDRR stays on P0, trained for 1200 episodes).** Five seeds per row: descriptive only.", "",
             f"The rule's level (RULE_DEPENDENCY worst-family validation loss) = {report['rule_level_validation']:.3f}. "
             "'Fixed policy' = last-5 worst-family mean of 10.5 (the collapsed policy seen in Stage 1).", ""]
    for arm, rows in report["arms"].items():
        lines += [f"## {arm}", "",
                  "| run | complete | score (mean last-5 worst-family) | median | collapses | within rule level | "
                  "fixed-policy seeds |", "|---|---|---|---|---|---|---|"]
        for name, r in rows.items():
            score = "n/a" if r["score"] is None else f"{r['score']:.3f}"
            med = "n/a" if r["median"] is None else f"{r['median']:.3f}"
            done = "yes" if r["complete"] else "missing " + ", ".join(map(str, r["missing_seeds"]))
            lines.append(f"| {name} | {done} | {score} | {med} | {r['collapses']} | {r['within_rule_level']} | "
                         f"{', '.join(map(str, r['fixed_policy_seeds'])) or '-'} |")
        lines += ["", "| seed | " + " | ".join(f"{n} last-5 / selected ep / dev loss" for n in rows) + " |",
                  "|---|" + "---|" * len(rows)]
        for seed in report["seeds"]:
            cells = []
            for r in rows.values():
                row = r["per_seed"].get(seed)
                cells.append("-" if row is None else f"{row['last5_worst_family_mean']:.3f} / "
                             f"{row['selected_episode']} / {row['development_loss']:.3f}")
            lines.append(f"| {seed} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"
