"""Per-metric comparison tables on the Step 4 HELD-OUT runs (no new experiments).

Every frozen unit stores, per case: mission_loss, recovery_success, horizon_capped_recovery_seconds (unrecovered
cases count as the full horizon; none are dropped), communication_bytes, energy (energy units spent by recovery
actions) and rejections (commands that failed). This script tabulates each metric for every arm and the contrast
COHEAL_QMIX minus each baseline (two-level bootstrap over seeds and cases, as in Step 3b). SECONDARY, descriptive:
only mission loss was a pre-declared endpoint (FREEZE.md); these tables add the remaining metrics of the paper.
Run from the CoHeal folder:  ..\\.venv\\Scripts\\python.exe experiments\\metrics_tables.py
"""
import json
from pathlib import Path
from statistics import mean

from coheal.scenarios import stabilisation as st

ROOT = Path("artifacts/step3b-stabilisation")
REPLICATES = 4000
METRICS = (("mission_loss", "Mission loss (outage-seconds, lower better)", "lower"),
           ("recovery_success", "Recovery success rate (higher better)", "higher"),
           ("horizon_capped_recovery_seconds", "Recovery time, s (capped at the 14 s horizon; lower better)", "lower"),
           ("communication_bytes", "Communication overhead, bytes (lower better)", "lower"),
           ("energy", "Energy spent by recovery actions, units (lower better)", "lower"),
           ("rejections", "Failed (rejected) commands per case (lower better)", "lower"))
MAIN = ("QMIX", "MATRA_ADAPTED", "GDRR_IMMORTAL", "GDRR_ON_R1")
SUITES = (("base_h", "R", MAIN, 8, "Base suite, setting R"),
          ("base_h", "A", MAIN, 6, "Base suite, setting A (only CoHeal has Seeds)"),
          ("base_h", "B", MAIN, 6, "Base suite, setting B (gray failures unseen in training)"),
          ("base_h", "C2", MAIN, 6, "Base suite, setting C2 (failed commands hold locks 2 s)"),
          ("c1_h", "R", MAIN + ("GDRR_REPLICATED", "GDRR_PROTECTED_TL"), 8, "5-UAV variants (C1), setting R"),
          ("d_h", "C2", ("COHEAL_NO_DEP", "MATRA_ADAPTED", "QMIX", "GDRR_IMMORTAL"), 8,
           "Agent-own-dependency suite (D), setting C2"),
          ("d_h", "R", ("COHEAL_NO_DEP", "MATRA_ADAPTED", "QMIX", "GDRR_IMMORTAL"), 8,
           "Agent-own-dependency suite (D), setting R"))
SEEDS = (7, 19, 31, 43, 59, 71, 83, 97)


def load(suite, setting, arms, n_seeds):
    choice = json.loads((ROOT / "stage1_choice.json").read_text(encoding="utf-8"))
    out = {}
    for arm in ("COHEAL_QMIX",) + arms:
        config = st.chosen_config(choice, arm)
        out[arm] = {seed: {c: {k: float(v) for k, v in m.items()} for c, m in json.loads(
            st.unit_path(ROOT, suite, setting, arm, config, seed).read_text(encoding="utf-8"))["evaluation"].items()}
            for seed in SEEDS[:n_seeds]}
    rules = json.loads((ROOT / f"{suite}-{setting}" / "rules.json").read_text(encoding="utf-8"))
    out["RULE_DEPENDENCY"] = {0: {c: {k: float(v) for k, v in m.items()}
                                  for c, m in rules["RULE_DEPENDENCY"]["development_eval"].items()}}
    return out


def fmt(x, metric):
    return f"{x:.3f}" if metric != "communication_bytes" else f"{x:.0f}"


def main():
    lines = ["# Held-out comparison per metric (SYNTHETIC; Step 4 HELD-OUT data, frozen checkpoints)", "",
             "Secondary, descriptive tables built from the Step 4 runs; no new experiment. Only mission loss was a "
             "pre-declared endpoint (FREEZE.md). Each cell: mean over seeds and cases [95% CI across seeds]. "
             f"Contrast = COHEAL_QMIX minus the baseline, two-level bootstrap ({REPLICATES} replicates; seeds then "
             "cases). **Bold** = CI excludes 0. ✓ = CoHeal better, ✗ = CoHeal worse. RULE_DEPENDENCY (the "
             "deterministic dependency rule) is context only. Recovery time counts unrecovered cases as the full "
             "14 s horizon (no case dropped). Deadlock rate is not measured (no deadlock detector is implemented).", ""]
    summary = {}
    for suite, setting, arms, n, title in SUITES:
        data = load(suite, setting, arms, n)
        cases = sorted(next(iter(data["COHEAL_QMIX"].values())))
        lines += [f"## {title} (`{suite}-{setting}`, {len(cases)} cases, {n} seeds)", ""]
        header = "| metric | COHEAL_QMIX | " + " | ".join(arms) + " | RULE_DEPENDENCY |"
        lines += ["### Values", "", header, "|---" * (len(arms) + 3) + "|"]
        for metric, label, _ in METRICS:
            cells = []
            for arm in ("COHEAL_QMIX",) + arms + ("RULE_DEPENDENCY",):
                per_seed = [mean(data[arm][s][c][metric] for c in cases) for s in data[arm]]
                ci = st.t_interval(per_seed)
                cells.append(fmt(mean(per_seed), metric) + (f" [{fmt(ci[0], metric)}, {fmt(ci[1], metric)}]" if ci else ""))
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines += ["", "### COHEAL_QMIX minus each baseline", "", "| metric | " + " | ".join(arms) + " |",
                  "|---" * (len(arms) + 1) + "|"]
        for metric, label, better in METRICS:
            cells = []
            for arm in arms:
                diffs = [mean(data["COHEAL_QMIX"][s][c][metric] for s in data["COHEAL_QMIX"])
                         - mean(data[arm][s][c][metric] for s in data[arm]) for c in cases]
                d = mean(diffs)
                lo, hi = st.two_level_bootstrap(data["COHEAL_QMIX"], data[arm], cases, metric, REPLICATES, 17)
                significant = lo > 0 or hi < 0
                good = (d < 0) if better == "lower" else (d > 0)
                mark = (" ✓" if good else " ✗") if significant else ""
                text = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" if metric != "communication_bytes" else f"{d:+.0f} [{lo:+.0f}, {hi:+.0f}]"
                cells.append((f"**{text}**" if significant else text) + mark)
                summary.setdefault(f"{suite}-{setting}", {}).setdefault(metric, {})[arm] = {
                    "difference": d, "ci95": [lo, hi], "coheal_better": good if significant else None}
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
        print(f"{suite}-{setting} done", flush=True)
    out = ROOT / "reports"
    (out / "H-metrics.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "H-metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(out / "H-metrics.md")}))


if __name__ == "__main__":
    main()
