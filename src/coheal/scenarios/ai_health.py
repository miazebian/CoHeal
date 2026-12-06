"""AI-health experiment (PLAN-AIH-XAI.md section 1; paper Sections III-D.2 and III-I.6).

Frozen Step 3b COHEAL_QMIX checkpoints act under controlled AI-level degradation while the infrastructure, faults
and dependency masks are unchanged. Arms differ only in the AI-health response:
  RAW            the (degraded) learned policy acts; no AI-health check
  HEALTH_AWARE   deployable monitor: weight integrity (SHA-256 vs the frozen artifact) -> DEGRADED -> reload the
                 trusted artifact held with the Seed; observation drift D_i > theta_D -> UNKNOWN -> the conservative
                 pre-validated action (the dependency rule's action) for that decision; otherwise the learned action
  ALWAYS_RULE    the dependency rule always (control: what the fallback alone is worth)
  ORACLE_SWITCH  the true degradation label triggers the same responses (bound; not deployable)
Degradations: W (Gaussian weight noise, scale x tensor std), O (each observation field -> UNKNOWN with probability
p, applied to the policy input only; the dependency mask is computed from delivered state, not from the network
input), S (distribution shift: the Experiment D policy meets agent-prerequisite failures never seen in training).
All results are SYNTHETIC. The performance branch of Eq. 11 needs n_min completed recoveries and cannot fire within
one episode; it is not exercised (disclosed).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch

from coheal.learning.environment import ROLES
from coheal.learning.observation import UNKNOWN
from coheal.learning.policies import resource_rule
from coheal.learning.qmix_networks import LocalController
from coheal.scenarios import stabilisation as st

RESERVED_SEED = 20261215          # FREEZE.md section 5
CASES = 48
ARMS = ("RAW", "HEALTH_AWARE", "ALWAYS_RULE", "ORACLE_SWITCH")
CONDITIONS = (("none", 0.0), ("W", .1), ("W", .3), ("W", 1.), ("O", .1), ("O", .3))
SEEDS = (7, 19, 31, 43, 59, 71, 83, 97)
DRIFT_QUANTILE = .99


# ---------------------------------------------------------------- data
def reserved_cases(parent: str, count: int = CASES):
    """Development-eval cases of the parent generator on the reserved seed (never used before)."""
    spec = replace(st.make_spec(parent, "R"), scenario_seed=RESERVED_SEED, evaluation_cases=count)
    return spec, st.suite_splits(parent, spec)["development_eval"]


def load_policy(root: Path, parent: str, seed: int, setting: str = "R"):
    """The frozen COHEAL_QMIX Q3 checkpoint, with the environment options it was trained with."""
    spec = st.make_spec(parent, setting)
    splits = st.suite_splits(parent, spec)
    network, _ = st.frozen_policy("COHEAL_QMIX", "Q3", spec, splits)
    path = root / f"{parent}-{setting}" / "checkpoints" / f"COHEAL_QMIX-Q3-seed{seed}.pt"
    network.load_state_dict(torch.load(path)["state_dict"])
    network.eval()
    opts, _, _ = st.learned_setup("COHEAL_QMIX", spec)
    return network, opts, spec, splits


def weights_sha(network: torch.nn.Module) -> str:
    buffer = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in network.state_dict().items()}, buffer)
    return sha256(buffer.getvalue()).hexdigest()


def damaged(network: torch.nn.Module, level: float, seed: int) -> torch.nn.Module:
    """A copy with Gaussian noise of scale ``level`` x (each tensor's std) on every weight tensor."""
    copy = deepcopy(network)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for tensor in copy.state_dict().values():
            if tensor.is_floating_point() and tensor.numel() > 1:
                tensor.add_(torch.randn(tensor.shape, generator=generator) * level * tensor.std())
    return copy


def corrupt(observation: tuple, probability: float, rng: Random) -> tuple:
    return tuple(UNKNOWN if rng.random() < probability else value for value in observation)


# ---------------------------------------------------------------- drift monitor (Eq. 11, D_i)
def drift_reference(observations: list[tuple]) -> dict:
    """Per field: [min, max] of known values and whether UNKNOWN occurred, from INTACT validation decisions."""
    n = len(observations[0])
    known = [[o[i] for o in observations if o[i] != UNKNOWN] for i in range(n)]
    reference = {"low": [min(v) if v else None for v in known], "high": [max(v) if v else None for v in known],
                 "unknown_seen": [any(o[i] == UNKNOWN for o in observations) for i in range(n)]}
    scores = sorted(drift(reference, o) for o in observations)
    reference["theta"] = scores[min(len(scores) - 1, int(DRIFT_QUANTILE * len(scores)))]
    reference["n_decisions"] = len(observations)
    return reference


def drift(reference: dict, observation: tuple) -> float:
    """D_i: fraction of fields that are UNKNOWN where UNKNOWN never occurred, or outside the reference range."""
    out = 0
    for i, value in enumerate(observation):
        if value == UNKNOWN:
            out += not reference["unknown_seen"][i]
        elif reference["low"][i] is None or not reference["low"][i] - 1e-9 <= value <= reference["high"][i] + 1e-9:
            out += 1
    return out / len(observation)


def alarm(reference: dict, observation: tuple) -> bool:
    return drift(reference, observation) > reference["theta"]


# ---------------------------------------------------------------- one episode
def episode(env, network, seed: int, arm: str, *, transform=None, monitor: dict | None = None,
            trusted: torch.nn.Module | None = None, trusted_sha: str | None = None,
            degraded: bool = False, oracle_rule: bool = False) -> dict:
    """``network`` is what was loaded (possibly damaged). ``transform`` corrupts the policy input."""
    fields = env.observation_fields
    integrity_alarm = False
    if arm == "HEALTH_AWARE" and trusted_sha is not None and weights_sha(network) != trusted_sha:
        integrity_alarm, network = True, trusted            # DEGRADED: reload the verified artifact
    if arm == "ORACLE_SWITCH" and degraded and trusted is not None:
        network = trusted
    observations = env.reset()
    masks = env.get_available_actions()
    controllers = {role: LocalController(network, index, seed + index) for index, role in enumerate(ROLES)}
    previous_instances, decisions, alarms, done = {}, 0, 0, False
    while not done:
        instances = {role: env.get_local_instance_id(role) for role in ROLES}
        for role in ROLES:
            if instances[role] != previous_instances.get(role):
                controllers[role].restore_instance(instances[role])
        previous_instances = instances
        joint = {}
        for role in ROLES:
            fed = transform(observations[role]) if transform else observations[role]
            action = controllers[role].select(fed, masks[role])
            use_rule = (arm == "ALWAYS_RULE"
                        or (arm == "ORACLE_SWITCH" and oracle_rule)
                        or (arm == "HEALTH_AWARE" and monitor is not None and alarm(monitor, fed)))
            if arm == "HEALTH_AWARE" and use_rule:
                alarms += 1
            if use_rule:
                action = resource_rule(fed, masks[role], fields)
                controllers[role].previous = action
            joint[role] = action
            decisions += 1
        observations, _, done, masks = env.step(joint)
    final = env.get_global_state()
    return {"mission_loss": final["mission_loss"],
            "recovery_success": final["trajectory"][-1]["mission_availability"] == 1,
            "integrity_alarm": integrity_alarm, "drift_alarms": alarms, "decisions": decisions}


def _reference_observations(network, opts, cases, seed: int) -> list[tuple]:
    """Observations the INTACT policy actually sees on development validation cases (the monitor's reference)."""
    seen = []
    for case in cases:
        env = case.environment(**opts)
        observations, masks = env.reset(), env.get_available_actions()
        controllers = {role: LocalController(network, i, seed + i) for i, role in enumerate(ROLES)}
        previous, done = {}, False
        while not done:
            instances = {role: env.get_local_instance_id(role) for role in ROLES}
            for role in ROLES:
                if instances[role] != previous.get(role):
                    controllers[role].restore_instance(instances[role])
            previous = instances
            seen += [observations[role] for role in ROLES]
            observations, _, done, masks = env.step({role: controllers[role].select(observations[role], masks[role])
                                                     for role in ROLES})
    return seen


# ---------------------------------------------------------------- experiment
def run_wo(root: Path, seeds=SEEDS, conditions=CONDITIONS, count: int = CASES, progress=None) -> dict:
    """W and O degradations on the c1 COHEAL_QMIX policies (setting R)."""
    _, cases = reserved_cases("c1", count)
    rows, monitors = [], {}
    for seed in seeds:
        network, opts, spec, splits = load_policy(root, "c1", seed)
        trusted_sha = weights_sha(network)
        monitor = drift_reference(_reference_observations(network, opts, splits["validation"], spec.evaluation_seed))
        monitors[seed] = {"theta": monitor["theta"], "n_decisions": monitor["n_decisions"]}
        for kind, level in conditions:
            for index, case in enumerate(cases):
                noise_seed = RESERVED_SEED + 1000 * seed + index
                loaded = damaged(network, level, noise_seed) if kind == "W" else network
                for arm in ARMS:
                    rng = Random(noise_seed)
                    transform = (lambda o, r=rng, p=level: corrupt(o, p, r)) if kind == "O" else None
                    result = episode(case.environment(**opts), loaded, spec.evaluation_seed, arm,
                                     transform=transform, monitor=monitor, trusted=network,
                                     trusted_sha=trusted_sha, degraded=kind != "none",
                                     oracle_rule=kind == "O")
                    rows.append({"seed": seed, "condition": f"{kind}:{level}", "case": case.name,
                                 "family": st.family(case), "arm": arm, **result})
        if progress:
            progress(f"AI-health W/O seed {seed} done")
    return {"rows": rows, "monitors": monitors}


def run_shift(root: Path, seeds=SEEDS, count: int = CASES, progress=None) -> dict:
    """S: the Experiment D policies (setting R) on the reserved d cases (18 seen, 18 unseen, 12 decoys)."""
    _, cases = reserved_cases("d", count)
    rows, monitors = [], {}
    for seed in seeds:
        network, opts, spec, splits = load_policy(root, "d", seed)
        monitor = drift_reference(_reference_observations(network, opts, splits["validation"], spec.evaluation_seed))
        monitors[seed] = {"theta": monitor["theta"], "n_decisions": monitor["n_decisions"]}
        for case in cases:
            unseen = st.family(case) == "prereq_unseen"
            for arm in ARMS:
                result = episode(case.environment(**opts), network, spec.evaluation_seed, arm, monitor=monitor,
                                 degraded=unseen, oracle_rule=unseen)
                rows.append({"seed": seed, "condition": "S", "case": case.name, "family": st.family(case),
                             "arm": arm, **result})
        if progress:
            progress(f"AI-health S seed {seed} done")
    return {"rows": rows, "monitors": monitors}


# ---------------------------------------------------------------- summary
def _table(rows, condition, arm, keep=lambda r: True) -> dict:
    out = {}
    for r in rows:
        if r["condition"] == condition and r["arm"] == arm and keep(r):
            out.setdefault(r["seed"], {})[r["case"]] = r
    return out


def _contrast(lhs: dict, rhs: dict, replicates: int) -> dict:
    cases = sorted(next(iter(lhs.values())))
    diffs = [mean(lhs[s][c]["mission_loss"] for s in lhs) - mean(rhs[s][c]["mission_loss"] for s in rhs) for c in cases]
    return {"mean_difference": mean(diffs), "n_cases": len(cases), "n_seeds": len(lhs),
            "two_level_ci95": st.two_level_bootstrap(lhs, rhs, cases, "mission_loss", replicates, 17),
            "case_wins_ties_losses": [sum(d < -1e-9 for d in diffs), sum(abs(d) <= 1e-9 for d in diffs),
                                      sum(d > 1e-9 for d in diffs)]}


def summarize(wo: dict, shift: dict, replicates: int = 10000) -> dict:
    rows = wo["rows"]
    report = {"label": "AI-health experiment (SYNTHETIC; reserved seed 20261215; frozen Step 3b checkpoints)",
              "monitors": {"W/O (c1)": wo["monitors"], "S (d)": shift["monitors"]}, "loss": {}, "endpoints": {}}
    for condition in sorted({r["condition"] for r in rows}):
        report["loss"][condition] = {arm: mean(r["mission_loss"] for r in rows
                                               if r["condition"] == condition and r["arm"] == arm) for arm in ARMS}
    intact = _table(rows, "none:0.0", "RAW")
    for condition in sorted({r["condition"] for r in rows} - {"none:0.0"}):
        raw = _table(rows, condition, "RAW")
        report["endpoints"][f"A1 {condition}: RAW(degraded) - RAW(intact)"] = _contrast(raw, intact, replicates)
        report["endpoints"][f"A2 {condition}: HEALTH_AWARE - RAW"] = _contrast(
            _table(rows, condition, "HEALTH_AWARE"), raw, replicates)
        report["endpoints"][f"context {condition}: ALWAYS_RULE - RAW"] = _contrast(
            _table(rows, condition, "ALWAYS_RULE"), raw, replicates)
    report["endpoints"]["A3 intact: HEALTH_AWARE - RAW"] = _contrast(_table(rows, "none:0.0", "HEALTH_AWARE"),
                                                                       intact, replicates)
    srows = shift["rows"]
    unseen = lambda r: r["family"] == "prereq_unseen"
    seen = lambda r: r["family"] != "prereq_unseen"
    report["endpoints"]["A2 S (unseen family): HEALTH_AWARE - RAW"] = _contrast(
        _table(srows, "S", "HEALTH_AWARE", unseen), _table(srows, "S", "RAW", unseen), replicates)
    report["endpoints"]["A3 S (seen + decoy): HEALTH_AWARE - RAW"] = _contrast(
        _table(srows, "S", "HEALTH_AWARE", seen), _table(srows, "S", "RAW", seen), replicates)
    report["endpoints"]["context S (unseen family): ALWAYS_RULE - RAW"] = _contrast(
        _table(srows, "S", "ALWAYS_RULE", unseen), _table(srows, "S", "RAW", unseen), replicates)
    report["loss"]["S"] = {f"{arm} | {name}": mean(r["mission_loss"] for r in srows if r["arm"] == arm and keep(r))
                           for arm in ARMS for name, keep in (("unseen", unseen), ("seen+decoy", seen))}
    report["detection"] = _detection(rows, srows)
    return report


def _detection(rows, srows) -> dict:
    """Episode-level alarms of HEALTH_AWARE against the offline degradation label."""
    out = {}
    for name, group, label in (("W/O", rows, lambda r: r["condition"] != "none:0.0"),
                               ("S", srows, lambda r: r["family"] == "prereq_unseen")):
        tp = fp = fn = tn = 0
        for r in group:
            if r["arm"] != "HEALTH_AWARE":
                continue
            raised = r["integrity_alarm"] or r["drift_alarms"] > 0
            truth = label(r)
            tp += raised and truth; fp += raised and not truth; fn += truth and not raised; tn += not truth and not raised
        out[name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
                     "false_alarm_rate": fp / (fp + tn) if fp + tn else None}
    for kind in ("W", "O"):
        group = [r for r in rows if r["arm"] == "HEALTH_AWARE" and r["condition"].startswith(kind)]
        out[f"{kind} episodes alarmed"] = sum(r["integrity_alarm"] or r["drift_alarms"] > 0 for r in group) / len(group)
    return out


def render(report: dict) -> str:
    lines = [f"# {report['label']}", "", "Negative Δ = left arm better (mission loss). A claim holds only where the "
             "95% CI excludes 0 (A1: > 0; A2: < 0; A3: upper bound <= +0.3).", "", "## Endpoints", "",
             "| endpoint | mean Δ | two-level 95% CI | case W/T/L | cases × seeds |", "|---|---|---|---|---|"]
    for name, v in report["endpoints"].items():
        ci = v["two_level_ci95"]
        lines.append(f"| {name} | {v['mean_difference']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                     f"{'/'.join(map(str, v['case_wins_ties_losses']))} | {v['n_cases']} × {v['n_seeds']} |")
    lines += ["", "## Mean mission loss per condition and arm", "", "| condition | " + " | ".join(ARMS) + " |",
              "|---|" + "---|" * len(ARMS)]
    for condition, values in report["loss"].items():
        if condition != "S":
            lines.append(f"| {condition} | " + " | ".join(f"{values[a]:.3f}" for a in ARMS) + " |")
    lines += ["", "Shift S (Experiment D policies):", ""]
    lines += [f"- {k}: {v:.3f}" for k, v in report["loss"]["S"].items()]
    lines += ["", "## Monitor detection (episode level, HEALTH_AWARE)", ""]
    lines += [f"- {k}: {json.dumps(v)}" for k, v in report["detection"].items()]
    lines += ["", "## Monitor thresholds (theta_D, 99th percentile of D_i on intact validation decisions)", ""]
    for group, values in report["monitors"].items():
        lines.append(f"- {group}: " + ", ".join(f"{s}: {v['theta']:.4f} (n={v['n_decisions']})" for s, v in values.items()))
    lines += ["", "Notes: W is caught by the integrity check (a hash mismatch is direct evidence of changed weights; "
              "it cannot detect an intact but unsuitable model). The Eq. 11 performance branch is not exercised "
              "within one episode. ALWAYS_RULE is reported so the monitor is not credited for what the rule "
              "fallback alone achieves.", ""]
    return "\n".join(lines)


def save(report: dict, wo: dict, shift: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "rows.json").write_text(json.dumps({"wo": wo, "shift": shift}), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(render(report), encoding="utf-8")
