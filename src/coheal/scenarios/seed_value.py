"""Step 0: do Recovery Seeds keep recovery possible at lower cost than redundancy?

SYNTHETIC MODEL RESULTS. Same generator, transport, executor and the same
DEVELOPMENT/VALIDATION systems as the Day-1 gate (``gray_failure_gate``); no
held-out split is generated. All arms use the same dependency-aware decision
rule, so differences come from the recovery-plane protection only:

  COHEAL_TWO     two original roles, no protection
  COHEAL_SEED    + one dormant Recovery Seed (can rebuild R1; paper Eq. 18:
                 the rebuilt agent uses the new host's own compute/power)
  COHEAL_COLD    + one cold standby with the SAME image, timing and costs
  MAR_OPTIMIZED  + one extra always-active agent R3

Seed/cold/R3 hosts are ranked on DEVELOPMENT faults only and frozen.

Fault strata (paired across arms):
  plane_loss  BOTH original roles are disabled at once (each by its host,
              compute or power) and each role's first task fails: "no recovery
              agent available". The case the paper's Seeds target.
  gray_pure / host_crash  one role disabled (from the Day-1 gate).
  stochastic / structural_stress  the Phase 11A correlated draws.

Costs (credits, bytes, CPU, energy) are SYNTHETIC assumptions from Phase 11A.
An arm that does not fit a budget profile is reported infeasible, never scored.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter
import json
import sys

from coheal.core.dependencies import EntityKind
from coheal.scenarios.correlated_resilience import (CORRELATIONS, HORIZON, POLICY_BYTES,
    GeneratedSystem, _budget_feasible, evaluate_case, fit_placement_policy,
    generate_system, resource_cost, sample_fault)
from coheal.scenarios.gray_failure_gate import (GateSpec, _bootstrap, _fmt, gate_manifest,
    gray_faults, paired)
from coheal.simulation.failures import FailureScenario


SEED_ARMS = ("COHEAL_TWO", "COHEAL_SEED", "COHEAL_COLD", "MAR_OPTIMIZED")
ARM_KIND = {"COHEAL_TWO": "none", "COHEAL_SEED": "seed", "COHEAL_COLD": "cold",
            "MAR_OPTIMIZED": "active"}
COMPARISONS = (("COHEAL_SEED", "COHEAL_TWO"), ("COHEAL_SEED", "MAR_OPTIMIZED"),
               ("COHEAL_SEED", "COHEAL_COLD"), ("MAR_OPTIMIZED", "COHEAL_TWO"))
STRATA = ("plane_loss", "gray_pure", "host_crash", "stochastic", "structural_stress")
METRICS = ("mission_loss", "restored", "capped_delay", "communication_bytes")
CODE_FILES = ("scenarios/seed_value.py", "scenarios/gray_failure_gate.py",
              "scenarios/correlated_resilience.py", "simulation/actions.py",
              "simulation/timeline.py", "core/dependencies.py",
              "reconstruction/evaluate.py", "simulation/delivered_observation.py")


@dataclass(frozen=True)
class SeedSpec:
    base_seed: int = 20261127          # same systems as the Day-1 gate
    sizes: tuple[int, ...] = (12, 24, 48)
    development_per_cell: int = 6
    validation_per_cell: int = 4
    include_stochastic: bool = True
    bootstrap_replicates: int = 10000

    def gate(self) -> GateSpec:
        return GateSpec(base_seed=self.base_seed, sizes=self.sizes,
                        development_per_cell=self.development_per_cell,
                        validation_per_cell=self.validation_per_cell,
                        include_stochastic=self.include_stochastic,
                        bootstrap_replicates=self.bootstrap_replicates)


def budget_profiles(base) -> dict:
    """SYNTHETIC caps. Each profile is a separate, explicitly assumed budget."""
    return {"base": base,
            "cpu_tight": replace(base, cpu_cap=.10),
            "energy_tight": replace(base, energy_cap=1.),
            "storage_tight": replace(base, storage_bytes=POLICY_BYTES - 1),
            "expanded": replace(base, placement_credits=8, storage_bytes=2 * POLICY_BYTES,
                                cpu_cap=.4, energy_cap=5.)}


def _disable(system: GeneratedSystem, role_id: str, kind: str) -> tuple[frozenset, frozenset]:
    """Failed UAVs / resources that disable ``role_id`` through ``kind``."""
    role = system.state.instances[role_id].role
    if kind == "host":
        return frozenset({role.host}), frozenset()
    function = next(item for item in role.required_functions if item.name == kind)
    return (frozenset(item.identifier for item in function.alternatives if item.kind is EntityKind.UAV),
            frozenset(item.identifier for item in function.alternatives
                      if item.kind is EntityKind.INFRASTRUCTURE))


def plane_loss_faults(system: GeneratedSystem) -> list[tuple[FailureScenario, dict]]:
    """Both original recovery roles disabled at once, one task per role failed."""
    state = system.state
    tasks = [sorted(task for task, service in state.services.items()
                    if role_id in service.task.responsible_role_ids)[0]
             for role_id in ("R1", "R2")]
    output = []
    for first, second in product(("host", "compute", "energy"), repeat=2):
        uavs1, res1 = _disable(system, "R1", first)
        uavs2, res2 = _disable(system, "R2", second)
        fault = FailureScenario(f"{system.system_id}:plane_loss:R1-{first}:R2-{second}",
            failed_uavs=uavs1 | uavs2, unavailable_resources=res1 | res2,
            failed_services=frozenset(tasks))
        output.append((fault, {"stratum": "plane_loss", "target_role": "R1+R2",
            "function": f"R1-{first}/R2-{second}", "target_task": tasks,
            "failed_uavs": sorted(uavs1 | uavs2), "unavailable_resources": sorted(res1 | res2)}))
    return output


def _row(system, fault, details, arm, result, wall) -> dict:
    outcome = result["outcome"]
    base = {"split": system.split, "system_id": system.system_id, "size": system.size,
            "family": system.family, "stratum": details["stratum"], "fault_id": fault.scenario_id,
            "fault_details": details, "arm": arm, "placement": result["placement"],
            "cost": result["cost"], "feasible_budget": result["feasible_budget"],
            "measured_wall_seconds": wall}
    if outcome is None:
        return {**base, "mission_loss": None, "restored": None, "capped_delay": None,
                "communication_bytes": None}
    events = outcome["events"]
    return {**base, "mission_loss": outcome["mission_loss"], "restored": outcome["restored"],
        "recovery_delay": outcome["recovery_delay"],
        "capped_delay": outcome["recovery_delay"] if outcome["recovery_delay"] is not None else HORIZON,
        "communication_bytes": outcome["runtime"]["communication_bytes"] + outcome["message_bytes"],
        "operational_roles_post_fault": outcome["operational_roles_post_fault"],
        "operational_roles_at_horizon": outcome["operational_roles_at_horizon"],
        "activation_attempted": any(event["subject"] == "recover:R1" and event["kind"] in
                                    ("action_start", "action_start_rejected", "activation_skipped")
                                    for event in events),
        "activation_completed": any(event["subject"] == "recover:R1" and event["kind"] in
                                    ("reconstruction", "standby_failover") for event in events),
        "selected_commands": outcome["selected_commands"], "events": events}


def run_seed_value(spec: SeedSpec = SeedSpec(), *, progress=None) -> dict:
    gate = spec.gate()
    generator = gate.generator()
    frozen = gate_manifest(gate)
    systems, excluded = [], []
    for split in frozen:
        for entry in frozen[split]:
            try:
                systems.append(generate_system(entry, generator))
            except AssertionError as error:
                excluded.append({**entry, "reason": str(error)})
    policy = fit_placement_policy([item for item in systems if item.split == "development"],
                                  generator)
    rows = []
    for number, system in enumerate(systems, 1):
        faults = plane_loss_faults(system)
        faults += [(fault, details) for fault, details in gray_faults(system, gate)
                   if details["stratum"] in ("gray_pure", "host_crash")]
        if spec.include_stochastic:
            for rho in CORRELATIONS:
                for index in range(generator.faults_per_level):
                    fault, details = sample_fault(system, generator, rho, index)
                    faults.append((fault, {**details, "target_role": None, "function": None}))
        for fault, details in faults:
            for arm in SEED_ARMS:
                start = perf_counter()
                result = evaluate_case(system, fault, arm, generator, placement_policy=policy)
                rows.append(_row(system, fault, details, arm, result, perf_counter() - start))
        if progress is not None:
            progress(f"[{number}/{len(systems)}] {system.system_id}: {len(faults)} faults x {len(SEED_ARMS)} arms")
    root = Path(__file__).resolve().parents[1]
    canonical = json.dumps({"spec": asdict(spec), "manifest": frozen}, sort_keys=True)
    report = {"label": "Step 0: Recovery Seed value vs redundancy (SYNTHETIC; development + validation only)",
        "spec": asdict(spec), "generator_spec": asdict(generator), "manifest": frozen,
        "excluded_systems": excluded,
        "placement_policy": {key: policy[key] for key in ("active_index", "standby_index")},
        "placement_scores_development_only": policy["development_coverage_scores"],
        "freeze": {"manifest_sha256": sha256(canonical.encode()).hexdigest(),
                   "code_sha256": {name: sha256((root / name).read_bytes()).hexdigest()
                                   for name in CODE_FILES}},
        "rows": rows}
    report["summary"] = summarize(rows, spec, generator)
    report["assumptions"] = ASSUMPTIONS
    return report


ASSUMPTIONS = {
    "decision_rule": "identical dependency-aware rule in every arm; only the protection differs",
    "seed_scope": "one Seed or cold vault protects R1 only (one 4,096-byte image); the extra active agent R3 can serve every task",
    "replacement": "rebuilt R1 uses the new host's compute/power (paper Eq. 18); its command channel is unchanged",
    "seed_vs_cold": "same host rank, image, activation stages, authority and cost vector, so equality is expected by construction",
    "costs": "credits/bytes/CPU/energy vectors are SYNTHETIC (seed/cold: 3 credits, 4,096 B, 0.02 CPU, 0.5 standby energy; active: 4 credits, 4,096 B, 0.20 CPU, 2.0 active energy)",
    "authority": "simulated exclusive permits; not a distributed protocol",
    "sampling_unit": "generated system; faults are paired repeated measures",
}


def summarize(rows: list[dict], spec: SeedSpec, generator) -> dict:
    output = {"comparisons": {}, "arms": {}, "budget_feasibility": {}, "cost_vectors": {}}
    for arm in SEED_ARMS:
        output["cost_vectors"][arm] = resource_cost(ARM_KIND[arm])
    for name, profile in budget_profiles(generator).items():
        output["budget_feasibility"][name] = {arm: _budget_feasible(resource_cost(ARM_KIND[arm]), profile)
                                              for arm in SEED_ARMS}
    for stratum in STRATA:
        for split in ("pooled", "development", "validation"):
            selected = [row for row in rows if row["stratum"] == stratum and row["feasible_budget"]
                        and (split == "pooled" or row["split"] == split)]
            if not selected:
                continue
            key = f"{stratum}|{split}"
            output["comparisons"][key] = {f"{lhs}-minus-{rhs}|{metric}":
                paired(selected, lhs, rhs, metric, spec.bootstrap_replicates, spec.base_seed + 7)
                for lhs, rhs in COMPARISONS for metric in METRICS}
            arms = {}
            for arm in SEED_ARMS:
                chosen = [row for row in selected if row["arm"] == arm]
                by_system = {}
                for row in chosen:
                    by_system.setdefault(row["system_id"], []).append(row["mission_loss"])
                losses = [mean(values) for values in by_system.values()]
                arms[arm] = {"fault_rows": len(chosen), "n_systems": len(losses),
                    "mission_loss_mean": mean(losses) if losses else None,
                    "mission_loss_ci95": _bootstrap(losses, spec.bootstrap_replicates, spec.base_seed + 1),
                    "restored": sum(row["restored"] for row in chosen),
                    "activation_attempted": sum(row["activation_attempted"] for row in chosen),
                    "activation_completed": sum(row["activation_completed"] for row in chosen),
                    "roles_operational_at_horizon_mean": (mean(row["operational_roles_at_horizon"]
                                                               for row in chosen) if chosen else None)}
            output["arms"][key] = arms
    return output


def render_report(report: dict) -> str:
    summary = report["summary"]
    header = ("| contrast | mean Δ | 95% CI (systems) | n sys | sys W/T/L | fault W/T/L | sign p |\n"
              "|---|---|---|---|---|---|---|")
    def line(result):
        ci = result["ci95"]
        w, t, l = result["system_wins_ties_losses"]
        fw, ft, fl = result["fault_wins_ties_losses"]
        return (f"| {result['lhs']} − {result['rhs']} | {_fmt(result['mean_difference'])} | "
                f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | {result['n_systems']} | "
                f"{w}/{t}/{l} | {fw}/{ft}/{fl} | {_fmt(result['sign_test_p_systems'], 4)} |")
    lines = [f"# {report['label']}", "",
             "Synthetic simulator. Costs, durations and failure probabilities are assumptions, not measurements.", "",
             f"- Manifest SHA-256: `{report['freeze']['manifest_sha256']}`",
             f"- Placement (frozen from development faults): {report['placement_policy']}",
             f"- Excluded systems: {len(report['excluded_systems'])}", "",
             "## Synthetic cost vectors and budget feasibility", "",
             "| arm | credits | bytes | CPU | active energy | standby energy | " +
             " | ".join(summary["budget_feasibility"]) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(summary["budget_feasibility"])]
    for arm, cost in summary["cost_vectors"].items():
        lines.append(f"| {arm} | {cost['credits']} | {cost['policy_bytes']} | {cost['cpu_fraction']} | "
                     f"{cost['active_energy']} | {cost['standby_energy']} | " +
                     " | ".join("feasible" if summary["budget_feasibility"][name][arm] else "**infeasible**"
                                for name in summary["budget_feasibility"]) + " |")
    lines += ["", "Negative Δ = left arm better (loss, delay, bytes); positive Δ = left arm better for `restored`.", ""]
    for stratum in STRATA:
        for split in ("pooled", "development", "validation"):
            key = f"{stratum}|{split}"
            if key not in summary["comparisons"]:
                continue
            lines += [f"## {stratum} — {split}", "",
                      "| arm | loss mean | 95% CI | restored/rows | activations started/completed | roles up at horizon |",
                      "|---|---|---|---|---|---|"]
            for arm, value in summary["arms"][key].items():
                ci = value["mission_loss_ci95"]
                lines.append(f"| {arm} | {_fmt(value['mission_loss_mean'])} | "
                             f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | "
                             f"{value['restored']}/{value['fault_rows']} | "
                             f"{value['activation_attempted']}/{value['activation_completed']} | "
                             f"{_fmt(value['roles_operational_at_horizon_mean'], 2)} |")
            for metric in METRICS:
                lines += ["", f"**{metric}**", "", header]
                lines += [line(summary["comparisons"][key][f"{lhs}-minus-{rhs}|{metric}"])
                          for lhs, rhs in COMPARISONS]
            lines.append("")
    lines += ["## Assumptions", ""] + [f"- **{k}**: {v}" for k, v in report["assumptions"].items()]
    return "\n".join(lines) + "\n"


def save_seed_value(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for name, key in (("spec.json", "spec"), ("generator_spec.json", "generator_spec"),
                      ("manifest.json", "manifest"), ("freeze.json", "freeze"),
                      ("excluded_systems.json", "excluded_systems")):
        (output / name).write_text(json.dumps(report[key], indent=2), encoding="utf-8")
    (output / "rows.jsonl").write_text("\n".join(json.dumps(row, allow_nan=False)
        for row in report["rows"]) + "\n", encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({key: value for key, value in report.items()
        if key != "rows"}, indent=2, allow_nan=False), encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
