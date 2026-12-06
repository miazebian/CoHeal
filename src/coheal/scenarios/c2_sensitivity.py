"""Step 3b C2 sensitivity sweep (WRITTEN, run after Stage 1). SYNTHETIC; development data.

How does the gap between CoHeal+Seed and a central rule co-hosted with R1 (+ the
same Seed) depend on the Seed timing? Grid (fixed before running):
  detection delay d  in {0.5, 1, 2, 3} s: when the Seed attempt starts after the
                     fault (heartbeat detection). The replicated controller's
                     R2 replica uses the SAME d to detect the primary's loss.
  activation scale a in {0.5, 1, 2, 4}: multiplies every synthetic activation
                     stage time and the transfer time (a = 1 is C2's default).
Deviation 5 (2026-11-30, after the first sweep run): a rebuilt controller (central, or
CoHeal's local R1 replacement) that finds no command it can issue from its delivered
observations decides again every DECISION_RETRY s (the message delay) instead of never.
In the first run, at a = 0.5 and d >= 2 the central rule's single decision came before its
own post-rebuild report was delivered and after the fault-time reports had expired
(max age 2 s), so it never re-planned (0/180 restored). This retry changes no first
decision, so cell (d = 1, a = 1) still reproduces C2 exactly (tested).
Cell (d = 1, a = 1) reproduces C2 exactly. The shared decision start (fault + 1 s)
and every other assumption are as in C2.

Arms per cell:
  COHEAL_SEED            decentralised rule + Seed
  GDRR_RULE_ON_R1        central rule co-hosted with R1 + Seed (as in C2)
  GDRR_RULE_REPLICATED   central rule with replicas in the R1 and R2 processes + Seed
Strata: R1 lost (3 faults), R2 lost (3, control), both lost (9).
Report: per cell, the mean gap (lhs minus rhs) per stratum with a system-level
bootstrap CI and system W/T/L (no p-value as headline: within a size the effect is
deterministic), plus the mean extra recovery delay, which is the mechanism
(gap = extra delay x the failed task's weight share).
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from coheal.scenarios.architecture_c2 import (C2Spec, CentralRule, _systems, protected_node, system_faults)
from coheal.scenarios.correlated_resilience import HORIZON, MESSAGE, evaluate_case, fit_placement_policy
from coheal.scenarios.gray_failure_gate import _bootstrap

DETECTION_DELAYS = (0.5, 1.0, 2.0, 3.0)
ACTIVATION_SCALES = (0.5, 1.0, 2.0, 4.0)
ARMS = ("COHEAL_SEED", "GDRR_RULE_ON_R1", "GDRR_RULE_REPLICATED")
CONTRASTS = (("COHEAL_SEED", "GDRR_RULE_ON_R1"), ("COHEAL_SEED", "GDRR_RULE_REPLICATED"),
             ("GDRR_RULE_REPLICATED", "GDRR_RULE_ON_R1"))
STRATA = ("R1_lost", "R2_lost", "both_lost")
DECISION_RETRY = MESSAGE.delay
CODE_FILES = ("scenarios/c2_sensitivity.py", "scenarios/architecture_c2.py", "scenarios/correlated_resilience.py",
              "simulation/timeline.py")


@dataclass(frozen=True)
class SweepSpec:
    c2: C2Spec = C2Spec()
    detection_delays: tuple[float, ...] = DETECTION_DELAYS
    activation_scales: tuple[float, ...] = ACTIVATION_SCALES
    bootstrap_replicates: int = 10000
    decision_retry: float | None = DECISION_RETRY
    max_systems: int | None = None          # tests only


def _central(arm: str, delay: float):
    if arm == "GDRR_RULE_ON_R1":
        return CentralRule("R1")
    if arm == "GDRR_RULE_REPLICATED":
        return CentralRule("replicated", failover_delay=delay)
    return None


def run_cell(systems, generator, policy, delay: float, scale: float,
             decision_retry: float | None = DECISION_RETRY) -> list[dict]:
    rows = []
    for system in systems:
        faults = system_faults(system)
        protected_node(system, faults)      # same exclusion rule as C2 (raises if no node is outside every fault)
        for fault, details in faults:
            for arm in ARMS:
                central = _central(arm, delay)
                result = evaluate_case(system, fault, arm, generator, placement_policy=policy, central=central,
                                       seed_detection_delay=delay, activation_scale=scale,
                                       decision_retry=decision_retry)
                outcome = result["outcome"]
                rows.append({"system_id": system.system_id, "size": system.size, "split": system.split,
                             "fault_id": fault.scenario_id, "stratum": details["stratum"], "arm": arm,
                             "detection_delay": delay, "activation_scale": scale,
                             "mission_loss": outcome["mission_loss"], "restored": outcome["restored"],
                             "recovery_delay": outcome["recovery_delay"],
                             "capped_delay": outcome["recovery_delay"] if outcome["recovery_delay"] is not None
                             else HORIZON,
                             "controller_log": central.log if central is not None else None})
    return rows


def run_sweep(spec: SweepSpec, output: Path, progress=None) -> dict:
    """Resumable: one rows file per (d, a) cell under output/cells/."""
    gate, generator, frozen, systems, excluded = _systems(spec.c2)
    policy = fit_placement_policy([s for s in systems if s.split == "development"], generator)
    if spec.max_systems is not None:
        systems = systems[:spec.max_systems]
    directory = output / "cells"
    directory.mkdir(parents=True, exist_ok=True)
    rows, timing = [], {}
    for delay in spec.detection_delays:
        for scale in spec.activation_scales:
            path = directory / f"d{delay}_a{scale}.jsonl"
            if path.exists():
                cell = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
                status = "reused"
            else:
                start = perf_counter()
                cell = run_cell(systems, generator, policy, delay, scale, spec.decision_retry)
                tmp = path.with_suffix(".tmp")
                tmp.write_text("\n".join(json.dumps(row, default=str) for row in cell) + "\n", encoding="utf-8")
                tmp.replace(path)
                timing[f"d{delay}_a{scale}"] = perf_counter() - start
                status = f"done in {timing[f'd{delay}_a{scale}']:.0f} s"
            rows += cell
            if progress is not None:
                progress(f"cell d={delay} a={scale}: {status} ({len(cell)} rows)")
    root = Path(__file__).resolve().parents[1]
    return {"label": "Step 3b C2 sensitivity sweep (SYNTHETIC; development + validation systems; rule-based)",
            "spec": asdict(spec), "excluded_systems": excluded, "cell_seconds": timing,
            "code_sha256": {name: sha256((root / name).read_bytes()).hexdigest() for name in CODE_FILES},
            "summary": (summary := summarize(rows, spec)),
            "no_advantage": no_advantage(summary, spec.detection_delays, spec.activation_scales),
            "not_restored": not_restored(rows), "timing_variety": timing_variety(rows)}


def not_restored(rows: list[dict]) -> dict:
    """Per cell, stratum and arm: cases NOT restored within the horizon (reported, never imputed)."""
    counts: dict[str, list[int]] = {}
    for r in rows:
        key = f"d={r['detection_delay']}|a={r['activation_scale']}|{r['stratum']}|{r['arm']}"
        entry = counts.setdefault(key, [0, 0])
        entry[0] += not r["restored"]
        entry[1] += 1
    return {key: {"not_restored": n, "cases": total} for key, (n, total) in counts.items() if n}


def timing_variety(rows: list[dict]) -> dict:
    """Per cell, stratum and arm: the distinct capped recovery delays across systems and faults."""
    seen: dict[str, set] = {}
    for r in rows:
        key = f"d={r['detection_delay']}|a={r['activation_scale']}|{r['stratum']}|{r['arm']}"
        seen.setdefault(key, set()).add(round(r["capped_delay"], 6))
    return {key: sorted(values) for key, values in seen.items()}


def summarize(rows: list[dict], spec: SweepSpec) -> dict:
    index = {(r["detection_delay"], r["activation_scale"], r["system_id"], r["fault_id"], r["arm"]): r for r in rows}
    out = {}
    for delay in spec.detection_delays:
        for scale in spec.activation_scales:
            for stratum in STRATA:
                keys = sorted({(r["system_id"], r["fault_id"]) for r in rows if r["detection_delay"] == delay
                               and r["activation_scale"] == scale and r["stratum"] == stratum})
                if not keys:
                    continue
                cell = {"arms": {}, "contrasts": {}}
                for arm in ARMS:
                    chosen = [index[(delay, scale, s, f, arm)] for s, f in keys]
                    cell["arms"][arm] = {"loss": mean(r["mission_loss"] for r in chosen),
                                         "restored": sum(r["restored"] for r in chosen), "n": len(chosen)}
                for lhs, rhs in CONTRASTS:
                    per_system, delays = {}, []
                    for s, f in keys:
                        a, b = index[(delay, scale, s, f, lhs)], index[(delay, scale, s, f, rhs)]
                        per_system.setdefault(s, []).append(a["mission_loss"] - b["mission_loss"])
                        delays.append(a["capped_delay"] - b["capped_delay"])
                    means = [mean(v) for v in per_system.values()]
                    cell["contrasts"][f"{lhs}-minus-{rhs}"] = {
                        "mean_gap": mean(means), "ci95_systems": _bootstrap(means, spec.bootstrap_replicates, 17),
                        "systems_w_t_l": [sum(m < -1e-9 for m in means), sum(abs(m) <= 1e-9 for m in means),
                                          sum(m > 1e-9 for m in means)],
                        "mean_recovery_delay_difference_s": mean(delays)}
                out[f"d={delay}|a={scale}|{stratum}"] = cell
    return out


TOLERANCE = 1e-9


def _threshold(values, flags) -> str:
    """Where along an ascending axis the gap is zero or reversed: none / all / <= x / >= x / not monotone."""
    hit = [v for v, f in zip(values, flags) if f]
    if not hit:
        return "none"
    if len(hit) == len(values):
        return "all"
    if all(flags[:len(hit)]):
        return f"<= {hit[-1]}"
    if all(flags[-len(hit):]):
        return f">= {hit[0]}"
    return "not monotone: " + ", ".join(map(str, hit))


def no_advantage(summary: dict, delays, scales) -> dict:
    """Per stratum and CoHeal contrast: every cell where CoHeal+Seed is NOT better on average
    (tie or reversed), cells better on average but with some systems reversed ("mixed"), and the
    activation-scale / detection-delay thresholds at which the gap becomes zero or reversed."""
    out = {}
    for stratum in STRATA:
        for lhs, rhs in CONTRASTS:
            if lhs != "COHEAL_SEED":
                continue
            name = f"{lhs}-minus-{rhs}"
            cells, flagged = [], set()
            for delay in delays:
                for scale in scales:
                    c = summary.get(f"d={delay}|a={scale}|{stratum}")
                    if c is None:
                        continue
                    v = c["contrasts"][name]
                    gap, losses = v["mean_gap"], v["systems_w_t_l"][2]
                    status = ("reversed" if gap > TOLERANCE else "tie" if gap >= -TOLERANCE
                              else "mixed" if losses else None)
                    if status is None:
                        continue
                    if status != "mixed":
                        flagged.add((delay, scale))
                    cells.append({"detection_delay": delay, "activation_scale": scale, "status": status,
                                  "mean_gap": gap, "ci95_systems": v["ci95_systems"],
                                  "systems_w_t_l": v["systems_w_t_l"],
                                  "mean_recovery_delay_difference_s": v["mean_recovery_delay_difference_s"]})
            out[f"{stratum}|{name}"] = {
                "cells": cells,
                "activation_threshold_per_delay": {str(d): _threshold(scales, [(d, a) in flagged for a in scales])
                                                   for d in delays},
                "delay_threshold_per_activation": {str(a): _threshold(delays, [(d, a) in flagged for d in delays])
                                                   for a in scales}}
    return out


def _no_advantage_section(report: dict) -> list[str]:
    spec = report["spec"]
    found = report.get("no_advantage") or no_advantage(report["summary"], spec["detection_delays"],
                                                       spec["activation_scales"])
    lines = ["## Cells where CoHeal+Seed has NO advantage (gap zero or reversed)", "",
             "Stated plainly, per stratum and contrast. 'tie' = mean gap 0; 'reversed' = CoHeal worse on average; "
             "'mixed' = CoHeal better on average but worse in some systems (W/T/L shown). R2_lost and both_lost "
             "are control strata where C2 found ties by construction (the controller survives / both wait for "
             "the Seed).", ""]
    for key, entry in found.items():
        stratum, name = key.split("|")
        lines.append(f"### {stratum}: {name}")
        if not entry["cells"]:
            lines += ["", "None: CoHeal+Seed is better on average in every cell, with no system reversed.", ""]
            continue
        lines += ["", "| d | a | status | gap [95% CI] | Δdelay | W/T/L |", "|---|---|---|---|---|---|"]
        for c in entry["cells"]:
            ci = c["ci95_systems"]
            lines.append(f"| {c['detection_delay']} | {c['activation_scale']} | **{c['status']}** | "
                         f"{c['mean_gap']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                         f"{c['mean_recovery_delay_difference_s']:+.2f}s | {'/'.join(map(str, c['systems_w_t_l']))} |")
        lines += ["", "Activation-scale threshold (per detection delay, where the gap is zero or reversed): "
                  + "; ".join(f"d={d}: a {t}" for d, t in entry["activation_threshold_per_delay"].items()),
                  "", "Detection-delay threshold (per activation scale): "
                  + "; ".join(f"a={a}: d {t}" for a, t in entry["delay_threshold_per_activation"].items()), ""]
    return lines


def _restoration_section(report: dict) -> list[str]:
    lines = ["## Not restored within the horizon", "",
             "Cases with no restoration by the horizon count at the capped delay in Δdelay; listed here plainly.", ""]
    missing = report.get("not_restored") or {}
    if not missing:
        lines += ["Every case of every arm was restored within the horizon.", ""]
    else:
        lines += ["| cell | stratum | arm | not restored |", "|---|---|---|---|"]
        for key, value in missing.items():
            d, a, stratum, arm = key.split("|")
            lines.append(f"| {d}, {a} | {stratum} | {arm} | {value['not_restored']}/{value['cases']} |")
        lines.append("")
    variety = report.get("timing_variety") or {}
    single = sum(len(v) == 1 for v in variety.values())
    if variety:
        lines += [f"Timing variety: in {single} of {len(variety)} (cell, stratum, arm) groups every system and fault "
                  "has the same recovery delay, so the system-level CIs reflect only differences in the failed "
                  "task's weight share, not timing diversity.", ""]
    return lines


def render(report: dict) -> str:
    spec, summary = report["spec"], report["summary"]
    lines = [f"# {report['label']}", "",
             "Rule-based test of the architecture, not trained GDRR. Gap = left minus right mission loss "
             "(negative = left better), system-level bootstrap CI. Δdelay = mean difference in capped recovery "
             "time (s): the mechanism, since gap = extra recovery delay × the failed task's weight share "
             "(see c2/INTERPRETATION.md). Cell d=1, a=1 = C2.", ""]
    if spec.get("decision_retry") is not None:
        lines += [f"Rebuilt controllers that find no issuable command decide again every {spec['decision_retry']} s "
                  "(Deviation 5; changes no first decision, so d=1, a=1 still equals C2).", ""]
    lines += _restoration_section(report)
    lines += _no_advantage_section(report)
    for stratum in STRATA:
        for name in [f"{l}-minus-{r}" for l, r in CONTRASTS]:
            lines += [f"## {stratum}: {name}", "",
                      "| detection d \\ activation a | " + " | ".join(f"a={a}" for a in spec["activation_scales"]) + " |",
                      "|---|" + "---|" * len(spec["activation_scales"])]
            for delay in spec["detection_delays"]:
                cells = []
                for scale in spec["activation_scales"]:
                    c = summary.get(f"d={delay}|a={scale}|{stratum}")
                    if c is None:
                        cells.append("n/a")
                        continue
                    v = c["contrasts"][name]
                    ci = v["ci95_systems"]
                    cells.append(f"{v['mean_gap']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] Δdelay {v['mean_recovery_delay_difference_s']:+.2f}s "
                                 f"({'/'.join(map(str, v['systems_w_t_l']))})")
                lines.append(f"| d={delay} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines) + "\n"


def save_sweep(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (output / "report.md").write_text(render(report), encoding="utf-8")


def compare_runs(new_cells: Path, old_cells: Path) -> dict:
    """Deviation 5 check: per cell, stratum and arm, how many cases changed (loss beyond 1e-9 or restored)."""
    def load(directory):
        out = {}
        for path in sorted(directory.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line:
                    r = json.loads(line)
                    out[(r["detection_delay"], r["activation_scale"], r["fault_id"], r["arm"])] = r
        return out
    new, old = load(new_cells), load(old_cells)
    if set(new) != set(old):
        raise ValueError("The two runs do not cover the same cells, cases and arms")
    changed: dict[str, list[int]] = {}
    for key, row in new.items():
        before = old[key]
        name = f"d={key[0]}|a={key[1]}|{row['stratum']}|{key[3]}"
        entry = changed.setdefault(name, [0, 0, 0])
        entry[1] += 1
        if abs(row["mission_loss"] - before["mission_loss"]) > 1e-9 or row["restored"] != before["restored"]:
            entry[0] += 1
            entry[2] += row["restored"] and not before["restored"]
    return {"cases": len(new),
            "changed": {k: {"changed": c, "cases": n, "newly_restored": r} for k, (c, n, r) in changed.items() if c},
            "default_cell_unchanged": not any(k.startswith("d=1.0|a=1.0|") for k, (c, _, _) in changed.items() if c)}


def render_comparison(result: dict) -> str:
    lines = ["# C2 sweep: decision-retry rerun vs first run (Deviation 5)", "",
             f"{result['cases']} (case, arm) rows compared. Default cell d=1, a=1 unchanged: "
             f"**{'yes' if result['default_cell_unchanged'] else 'NO (stop and report)'}**.", ""]
    if not result["changed"]:
        return "\n".join(lines + ["No case changed.", ""])
    lines += ["| cell | stratum | arm | changed | newly restored |", "|---|---|---|---|---|"]
    for key, value in result["changed"].items():
        d, a, stratum, arm = key.split("|")
        lines.append(f"| {d}, {a} | {stratum} | {arm} | {value['changed']}/{value['cases']} | {value['newly_restored']} |")
    return "\n".join(lines) + "\n"
