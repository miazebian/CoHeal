"""Day-1 go/no-go gate: does dependency-aware recovery beat liveness-based
reassignment when an agent's host is alive but one of its prerequisites is not?

SYNTHETIC MODEL RESULTS. Everything here runs inside the Phase 11A generator,
delivered-report transport, action catalog, authority model and timed executor
(``correlated_resilience``). Only DEVELOPMENT and VALIDATION systems are
generated; this module never creates or reads a held-out split.

Fault strata (all paired across arms; same fault object for every arm):
  gray_pure   one assigned role keeps a live host, every alternative of ONE
              required function (command_channel / compute / energy) fails,
              and one task assigned to that role fails. Nothing else fails.
  gray_noisy  the same, plus independent Bernoulli(p) background failures on
              the Phase 11A component universe, never on the target host.
  host_crash  NEGATIVE CONTROL: the assigned role's host itself dies (visible
              to a liveness check) and the same task fails.
  stochastic / structural_stress  the unchanged Phase 11A correlated draws.

The gate criterion is fixed here, before any run: PASS iff the pooled
(development + validation) gray_pure system-level paired difference
COHEAL_TWO - LIVENESS_ONLY in mission loss has a 95% bootstrap interval whose
upper bound is below zero.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from math import comb
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter
import json
import sys

from coheal.core.dependencies import EntityKind, operationally_available
from coheal.scenarios.correlated_resilience import (CORRELATIONS, HORIZON, MESSAGE, SIZES,
    GeneratedSystem, GeneratorSpec, _id_seed, evaluate_case, generate_system, sample_fault)
from coheal.simulation.failures import FailureScenario, apply_failure


GATE_ARMS = ("BLIND_TWO", "SIMPLE_FAILOVER", "LIVENESS_ONLY", "LIVENESS_RETRY",
             "COHEAL_TWO", "COHEAL_RETRY")
PRIMARY = ("COHEAL_TWO", "LIVENESS_ONLY")
COMPARISONS = (
    PRIMARY,                                # pre-declared gate contrast
    ("COHEAL_TWO", "SIMPLE_FAILOVER"),      # continuity with Phase 11A
    ("COHEAL_TWO", "LIVENESS_RETRY"),       # strong simple baseline
    ("COHEAL_RETRY", "LIVENESS_RETRY"),     # both arms allowed to retry
    ("LIVENESS_ONLY", "SIMPLE_FAILOVER"),   # baseline sanity check
)
STRATA = ("gray_pure", "gray_noisy", "gray_all", "host_crash", "stochastic", "structural_stress")
# metric -> True when a larger value is better
METRICS = {"mission_loss": False, "capped_delay": False, "restored": True,
           "communication_bytes": False}
CODE_FILES = ("scenarios/gray_failure_gate.py", "scenarios/correlated_resilience.py",
              "simulation/timeline.py", "simulation/actions.py",
              "simulation/delivered_observation.py", "core/dependencies.py",
              "learning/observation.py")


@dataclass(frozen=True)
class GateSpec:
    base_seed: int = 20261127          # new seeds; distinct from Phase 11A's 11071
    sizes: tuple[int, ...] = SIZES
    development_per_cell: int = 6
    validation_per_cell: int = 4
    retry_detection_delay: float = MESSAGE.delay
    gray_background_probability: float = .18
    include_stochastic: bool = True
    bootstrap_replicates: int = 10000

    def __post_init__(self):
        if (min(self.development_per_cell, self.validation_per_cell) < 1
                or not self.sizes or any(size < 12 for size in self.sizes)
                or self.retry_detection_delay < 0
                or not 0 <= self.gray_background_probability <= 1
                or self.bootstrap_replicates < 100):
            raise ValueError("Invalid gate specification")

    def generator(self) -> GeneratorSpec:
        # held_out_per_cell must be >= 1 for GeneratorSpec validation; the gate
        # never generates those identities (see gate_manifest).
        return GeneratorSpec(sizes=self.sizes, development_per_cell=self.development_per_cell,
                             validation_per_cell=self.validation_per_cell,
                             held_out_per_cell=1, base_seed=self.base_seed)


def gate_manifest(spec: GateSpec) -> dict[str, list[dict]]:
    """Freeze development/validation identities only. No held-out split exists here."""
    generator = spec.generator()
    output = {}
    for split, count in (("development", spec.development_per_cell),
                         ("validation", spec.validation_per_cell)):
        output[split] = [{"system_id": f"{split}-{size}-{family}-{index}",
                          "size": size, "family": family, "index": index,
                          "generator_seed": _id_seed(generator, split, size, family, index)}
                         for size in spec.sizes for family in ("diverse", "shared_risk")
                         for index in range(count)]
    return output


def _components(system: GeneratedSystem) -> set[str]:
    """The Phase 11A fault universe (same as ``sample_fault``)."""
    names = {name for domain in system.shared_domains for name in domain}
    names.update(system.candidates)
    names.update(service.provider for service in system.state.services.values())
    names.update(resource for resource in system.state.network.resources
                 if resource.startswith(("compute:", "power:")))
    return names


def gray_faults(system: GeneratedSystem, spec: GateSpec) -> list[tuple[FailureScenario, dict]]:
    """Enumerate gray and host-crash faults for every role and required function."""
    state = system.state
    output = []
    for role_id, instance in sorted(state.instances.items()):
        role = instance.role
        tasks = sorted(task for task, service in state.services.items()
                       if role_id in service.task.responsible_role_ids)
        if not tasks:
            continue
        task = tasks[0]
        for function in role.required_functions:
            uavs = frozenset(item.identifier for item in function.alternatives
                             if item.kind is EntityKind.UAV)
            resources = frozenset(item.identifier for item in function.alternatives
                                  if item.kind is EntityKind.INFRASTRUCTURE)
            if role.host in uavs:
                raise AssertionError("A gray fault must not fail the role's own host")
            for variant in ("gray_pure", "gray_noisy"):
                background = set()
                seed = None
                if variant == "gray_noisy":
                    seed = int.from_bytes(sha256(
                        f"{system.system_id}:{role_id}:{function.name}:{spec.base_seed}".encode()
                    ).digest()[:8], "big")
                    rng = Random(seed)
                    for name in sorted(_components(system) - {role.host}):
                        if rng.random() < spec.gray_background_probability:
                            background.add(name)
                failed_uavs = uavs | frozenset(name for name in background if name in state.network.nodes)
                failed_resources = resources | frozenset(
                    name for name in background if name in state.network.resources)
                fault = FailureScenario(f"{system.system_id}:{variant}:{role_id}:{function.name}",
                    failed_uavs=failed_uavs, unavailable_resources=failed_resources,
                    failed_services=frozenset({task}))
                after = apply_failure(state, fault)
                output.append((fault, {"stratum": variant, "target_role": role_id,
                    "function": function.name, "target_task": task, "background_seed": seed,
                    "background_components": sorted(background),
                    "failed_uavs": sorted(failed_uavs), "unavailable_resources": sorted(failed_resources),
                    # The defining gray property, checked on simulator truth:
                    "host_alive": after.network.is_operational(role.host),
                    "role_operational": operationally_available(after.instances[role_id].role,
                                                                after.network)}))
        fault = FailureScenario(f"{system.system_id}:host_crash:{role_id}",
            failed_uavs=frozenset({role.host}), failed_services=frozenset({task}))
        output.append((fault, {"stratum": "host_crash", "target_role": role_id,
            "function": "host", "target_task": task, "failed_uavs": [role.host],
            "unavailable_resources": [], "host_alive": False, "role_operational": False}))
    return output


def _row(system: GeneratedSystem, fault: FailureScenario, details: dict, arm: str,
         result: dict, wall: float) -> dict:
    outcome = result["outcome"]
    return {"split": system.split, "system_id": system.system_id, "size": system.size,
        "family": system.family, "graph_digest": system.graph_digest,
        "stratum": details["stratum"], "fault_id": fault.scenario_id, "fault_details": details,
        "arm": arm, "rule": result.get("rule"),
        "mission_loss": outcome["mission_loss"], "restored": outcome["restored"],
        "recovery_delay": outcome["recovery_delay"],
        # Horizon-capped: an unresolved case counts the full post-fault horizon.
        "capped_delay": (outcome["recovery_delay"] if outcome["recovery_delay"] is not None
                         else HORIZON),
        "communication_bytes": outcome["runtime"]["communication_bytes"] + outcome["message_bytes"],
        "execution_energy": outcome["runtime"]["execution_energy"],
        "actionable": outcome["actionable"], "unresolved_tasks": outcome["unresolved_tasks"],
        "retries": outcome["retries"], "selected_commands": outcome["selected_commands"],
        "rejections": sum(event["kind"] == "action_start_rejected" for event in outcome["events"]),
        "events": outcome["events"], "measured_wall_seconds": wall}


def run_gray_gate(spec: GateSpec = GateSpec(), *, progress=None) -> dict:
    frozen = gate_manifest(spec)
    generator = spec.generator()
    systems, excluded = [], []
    for split in frozen:
        for entry in frozen[split]:
            try:
                systems.append(generate_system(entry, generator))
            except AssertionError as error:  # recorded, never silently dropped
                excluded.append({**entry, "reason": str(error)})
    digests = [system.graph_digest for system in systems]
    if len(digests) != len(set(digests)):
        raise AssertionError("Generated dependency graphs overlap")
    rows = []
    for number, system in enumerate(systems, 1):
        faults = gray_faults(system, spec)
        if spec.include_stochastic:
            for rho in CORRELATIONS:
                for index in range(generator.faults_per_level):
                    fault, details = sample_fault(system, generator, rho, index)
                    faults.append((fault, {**details, "target_role": None,
                                           "function": None, "target_task": None}))
        for fault, details in faults:
            for arm in GATE_ARMS:
                start = perf_counter()
                result = evaluate_case(system, fault, arm, generator,
                                       retry_detection_delay=spec.retry_detection_delay)
                rows.append(_row(system, fault, details, arm, result, perf_counter() - start))
        if progress is not None:
            progress(f"[{number}/{len(systems)}] {system.system_id}: {len(faults)} faults x {len(GATE_ARMS)} arms")
    summary = summarize(rows, spec)
    return {"label": "Day-1 gray-failure gate (SYNTHETIC MODEL RESULTS; development + validation only)",
        "gate_spec": asdict(spec), "generator_spec": asdict(generator),
        "manifest": frozen, "excluded_systems": excluded,
        "freeze": freeze_record(spec, frozen),
        "rows": rows, "summary": summary, "assumptions": ASSUMPTIONS}


ASSUMPTIONS = {
    "sampling_unit": "generated system identity; faults within a system are paired repeated measures",
    "statistics": "percentile bootstrap over systems of per-system mean paired differences; exact two-sided sign test over systems with nonzero difference",
    "matched": "all arms: same two original roles, hosts, budgets, action catalog, delivered reports (0.5 s delay, 2 s expiry), authority, fault object and timed executor",
    "coordination": "all fixed-hardware arms share the Phase 11A assigned-first ordering: an idealized tie-break between roles, not a modeled protocol",
    "liveness_only": "assigned role acts while its own host is alive; another role takes over only when every assigned role's host is silent in the taker's delivered view; no dependency edges are consulted",
    "retry": "a rejected/interrupted command is known to peers reachable from the rejecting host after retry_detection_delay (SYNTHETIC; default 0.5 s = report delay, which favors the baseline); 16 bytes per notification",
    "gray_failure": "host alive and every alternative of one required function down; checked on simulator truth per fault (host_alive, role_operational)",
    "synthetic": "durations, message delay, byte charges, energy budgets, failure probabilities and topology are synthetic model parameters, not measurements",
    "measured": "only measured_wall_seconds (this machine's evaluation time) is a measurement",
}


def freeze_record(spec: GateSpec, frozen: dict) -> dict:
    root = Path(__file__).resolve().parents[1]
    canonical = json.dumps({"gate_spec": asdict(spec), "manifest": frozen}, sort_keys=True)
    return {"manifest_sha256": sha256(canonical.encode()).hexdigest(),
            "code_sha256": {name: sha256((root / name).read_bytes()).hexdigest()
                            for name in CODE_FILES}}


# ----------------------------------------------------------------- statistics

def _bootstrap(values: list[float], replicates: int, seed: int) -> list[float] | None:
    if not values:
        return None
    rng = Random(seed)
    estimates = sorted(mean(rng.choice(values) for _ in values) for _ in range(replicates))
    return [estimates[int(.025 * replicates)], estimates[int(.975 * replicates) - 1]]


def _sign_test(wins: int, losses: int) -> float | None:
    """Exact two-sided binomial sign test, ties excluded."""
    n = wins + losses
    if n == 0:
        return None
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n
    return min(1., 2 * tail)


def _value(row: dict, metric: str) -> float:
    return float(row[metric])


def _select(rows: list[dict], stratum: str, split: str) -> list[dict]:
    strata = ("gray_pure", "gray_noisy") if stratum == "gray_all" else (stratum,)
    return [row for row in rows if row["stratum"] in strata
            and (split == "pooled" or row["split"] == split)]


def paired(rows: list[dict], lhs: str, rhs: str, metric: str, replicates: int,
           seed: int) -> dict:
    larger_better = METRICS[metric]
    right = {(row["system_id"], row["fault_id"]): row for row in rows if row["arm"] == rhs}
    per_system: dict[str, list[float]] = {}
    fault_wins = fault_ties = fault_losses = 0
    for row in rows:
        if row["arm"] != lhs:
            continue
        other = right.get((row["system_id"], row["fault_id"]))
        if other is None:
            continue
        delta = _value(row, metric) - _value(other, metric)
        per_system.setdefault(row["system_id"], []).append(delta)
        better = delta > 1e-9 if larger_better else delta < -1e-9
        worse = delta < -1e-9 if larger_better else delta > 1e-9
        fault_wins += better
        fault_losses += worse
        fault_ties += not better and not worse
    system_means = [mean(values) for values in per_system.values()]
    wins = sum((value > 1e-9) if larger_better else (value < -1e-9) for value in system_means)
    losses = sum((value < -1e-9) if larger_better else (value > 1e-9) for value in system_means)
    return {"lhs": lhs, "rhs": rhs, "metric": metric,
        "direction": "larger is better" if larger_better else "smaller is better",
        "mean_difference": mean(system_means) if system_means else None,
        "ci95": _bootstrap(system_means, replicates, seed),
        "n_systems": len(system_means), "n_fault_pairs": fault_wins + fault_ties + fault_losses,
        "system_wins_ties_losses": [wins, len(system_means) - wins - losses, losses],
        "fault_wins_ties_losses": [fault_wins, fault_ties, fault_losses],
        "sign_test_p_systems": _sign_test(wins, losses)}


def _arm_table(rows: list[dict], replicates: int, seed: int) -> dict:
    output = {}
    for arm in GATE_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        by_system: dict[str, list[float]] = {}
        for row in selected:
            by_system.setdefault(row["system_id"], []).append(row["mission_loss"])
        losses = [mean(values) for values in by_system.values()]
        output[arm] = {"n_systems": len(losses), "fault_rows": len(selected),
            "mission_loss_mean": mean(losses) if losses else None,
            "mission_loss_ci95": _bootstrap(losses, replicates, seed),
            "restored": sum(row["restored"] for row in selected),
            "capped_delay_mean": mean(row["capped_delay"] for row in selected) if selected else None,
            "communication_bytes_mean": (mean(row["communication_bytes"] for row in selected)
                                         if selected else None),
            "rejected_starts": sum(row["rejections"] for row in selected),
            "retries_triggered": sum(len(row["retries"]) for row in selected)}
    return output


def summarize(rows: list[dict], spec: GateSpec) -> dict:
    replicates = spec.bootstrap_replicates
    output = {"comparisons": {}, "arms": {}, "breakdowns": {}, "diagnostics": {}}
    for stratum in STRATA:
        for split in ("development", "validation", "pooled"):
            selected = _select(rows, stratum, split)
            if not selected:
                continue
            key = f"{stratum}|{split}"
            output["arms"][key] = _arm_table(selected, replicates, spec.base_seed + 1)
            output["comparisons"][key] = {f"{lhs}-minus-{rhs}|{metric}":
                paired(selected, lhs, rhs, metric, replicates, spec.base_seed + 7)
                for lhs, rhs in COMPARISONS for metric in METRICS}
            faults = {(row["system_id"], row["fault_id"]) for row in selected}
            restored_any = {(row["system_id"], row["fault_id"]) for row in selected if row["restored"]}
            output["diagnostics"][key] = {"fault_pairs": len(faults),
                "no_arm_restores": len(faults - restored_any)}
    gray = _select(rows, "gray_all", "pooled")
    for label, field in (("family", "family"), ("size", "size")):
        for stratum in ("gray_pure", "gray_noisy"):
            selected = _select(rows, stratum, "pooled")
            for value in sorted({row[field] for row in selected}):
                subset = [row for row in selected if row[field] == value]
                output["breakdowns"][f"{stratum}|{label}={value}"] = {
                    f"{lhs}-minus-{rhs}": paired(subset, lhs, rhs, "mission_loss",
                                                 replicates, spec.base_seed + 7)
                    for lhs, rhs in (PRIMARY, ("COHEAL_TWO", "LIVENESS_RETRY"))}
    for function in sorted({row["fault_details"]["function"] for row in gray}):
        subset = [row for row in gray if row["fault_details"]["function"] == function]
        output["breakdowns"][f"gray_all|function={function}"] = {
            f"{lhs}-minus-{rhs}": paired(subset, lhs, rhs, "mission_loss",
                                         replicates, spec.base_seed + 7)
            for lhs, rhs in (PRIMARY, ("COHEAL_TWO", "LIVENESS_RETRY"))}
    output["diagnostics"]["gray_property_violations"] = sum(
        row["stratum"].startswith("gray") and row["arm"] == GATE_ARMS[0]
        and not (row["fault_details"]["host_alive"] and not row["fault_details"]["role_operational"])
        for row in rows)
    primary = output["comparisons"].get("gray_pure|pooled", {}).get(
        f"{PRIMARY[0]}-minus-{PRIMARY[1]}|mission_loss")
    ci = primary["ci95"] if primary else None
    output["gate"] = {"criterion": "pooled gray_pure COHEAL_TWO - LIVENESS_ONLY mission loss, "
                                   "95% system-bootstrap upper bound < 0",
        "result": primary,
        "decision": ("PASS" if ci is not None and ci[1] < 0 else "FAIL")}
    return output


# --------------------------------------------------------------------- output

def _fmt(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _comparison_line(result: dict) -> str:
    ci = result["ci95"]
    w, t, l = result["system_wins_ties_losses"]
    fw, ft, fl = result["fault_wins_ties_losses"]
    return (f"| {result['lhs']} − {result['rhs']} | {_fmt(result['mean_difference'])} | "
            f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | {result['n_systems']} | "
            f"{w}/{t}/{l} | {fw}/{ft}/{fl} | {_fmt(result['sign_test_p_systems'], 4)} |")


def render_report(report: dict) -> str:
    summary = report["summary"]
    gate = summary["gate"]
    spec = report["gate_spec"]
    lines = [f"# {report['label']}", "",
        "All numbers come from a synthetic simulator. Durations, delays, byte charges, budgets, "
        "topologies and failure probabilities are model assumptions, not measurements.", "",
        f"- Systems: {sum(len(v) for v in report['manifest'].values())} identities "
        f"({len(report['manifest']['development'])} development, {len(report['manifest']['validation'])} validation); "
        f"excluded at generation: {len(report['excluded_systems'])}",
        f"- Base seed {spec['base_seed']}; retry detection delay {spec['retry_detection_delay']} s; "
        f"gray background p = {spec['gray_background_probability']}",
        f"- Manifest SHA-256: `{report['freeze']['manifest_sha256']}`",
        f"- Gray-property violations (must be 0): {summary['diagnostics']['gray_property_violations']}", "",
        "## Gate (criterion fixed in code before the run)", "",
        f"**{gate['decision']}**: {gate['criterion']}.", ""]
    header = ("| contrast | mean Δ | 95% CI (systems) | n sys | sys W/T/L | fault W/T/L | sign p |\n"
              "|---|---|---|---|---|---|---|")
    if gate["result"]:
        lines += [header, _comparison_line(gate["result"]), ""]
    lines += ["Negative Δ = left arm better for loss, delay and bytes; positive Δ = left arm "
              "better for `restored`. W/T/L are counted from the left arm's side.", ""]
    for stratum in STRATA:
        for split in ("pooled", "development", "validation"):
            key = f"{stratum}|{split}"
            if key not in summary["comparisons"]:
                continue
            diag = summary["diagnostics"][key]
            lines += [f"## {stratum} — {split}", "",
                      f"Fault pairs: {diag['fault_pairs']}; no arm restores: {diag['no_arm_restores']}", ""]
            for metric in METRICS:
                lines += [f"**{metric}**", "", header]
                lines += [_comparison_line(summary["comparisons"][key][f"{lhs}-minus-{rhs}|{metric}"])
                          for lhs, rhs in COMPARISONS]
                lines.append("")
            lines += ["| arm | loss mean | loss 95% CI | restored/rows | capped delay | bytes | rejected starts | retries |",
                      "|---|---|---|---|---|---|---|---|"]
            for arm, value in summary["arms"][key].items():
                ci = value["mission_loss_ci95"]
                lines.append(f"| {arm} | {_fmt(value['mission_loss_mean'])} | "
                             f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | "
                             f"{value['restored']}/{value['fault_rows']} | {_fmt(value['capped_delay_mean'])} | "
                             f"{_fmt(value['communication_bytes_mean'], 1)} | {value['rejected_starts']} | "
                             f"{value['retries_triggered']} |")
            lines.append("")
    lines += ["## Breakdowns (pooled, mission loss)", "", header]
    for key, contrasts in summary["breakdowns"].items():
        for result in contrasts.values():
            lines.append(_comparison_line(result).replace("| ", f"| {key}: ", 1))
    lines += ["", "## Assumptions", ""]
    lines += [f"- **{key}**: {value}" for key, value in report["assumptions"].items()]
    return "\n".join(lines) + "\n"


def save_gray_gate(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for name, key in (("gate_spec.json", "gate_spec"), ("generator_spec.json", "generator_spec"),
                      ("manifest.json", "manifest"), ("freeze.json", "freeze"),
                      ("excluded_systems.json", "excluded_systems")):
        (output / name).write_text(json.dumps(report[key], indent=2), encoding="utf-8")
    (output / "rows.jsonl").write_text("\n".join(json.dumps(row, allow_nan=False)
        for row in report["rows"]) + "\n", encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(
        {"label": report["label"], "gate": report["summary"]["gate"],
         **{key: value for key, value in report["summary"].items() if key != "gate"},
         "assumptions": report["assumptions"]}, indent=2, allow_nan=False), encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
