"""Reproducible, bounded five-UAV architecture search over modeled faults."""

from dataclasses import asdict, dataclass
from itertools import combinations
from math import fsum
from random import Random
import json
from pathlib import Path

from coheal.scenarios.architecture_demo import _case, _cost, _feasible, _setup, POLICY_BYTES
from coheal.simulation.failover import DeploymentBudget
from coheal.simulation.failures import FailureScenario
from coheal.reconstruction.authority import AuthorityPermits
from coheal.simulation.actions import ActivateStandby, Reconstruct, apply_action
from coheal.simulation.failures import apply_failure
from coheal.simulation.state import ActiveInstance
from coheal.core.dependencies import EntityKind, EntityRef, RequiredFunction
from dataclasses import replace


@dataclass(frozen=True)
class SearchBudget:
    credits: int
    storage_bytes: int
    active_energy: float
    standby_energy: float
    cpu_fraction: float
    coordination_bytes: int

    def admits(self, group) -> bool:
        cost = _cost(group)
        return (_feasible(group, DeploymentBudget(self.credits, self.storage_bytes,
                                                   self.active_energy + self.standby_energy))
                and cost["active_energy_per_horizon"] <= self.active_energy
                and cost["standby_energy_per_horizon"] <= self.standby_energy
                and cost["cpu_utilization"] <= self.cpu_fraction
                and cost["coordination_bytes_per_horizon"] <= self.coordination_bytes)


def enumerate_faults(base) -> tuple[FailureScenario, ...]:
    nodes = tuple(sorted(base.network.nodes))
    links = tuple(sorted({(link.source, link.target) for link in base.network.links}))
    faults = [FailureScenario(f"host_{node}", failed_uavs=frozenset((node,))) for node in nodes]
    faults += [FailureScenario(f"hosts_{left}_{right}", failed_uavs=frozenset((left, right)))
               for left, right in combinations(nodes, 2)]
    faults += [FailureScenario(f"link_{source}_{target}", failed_links=frozenset(((source, target),)))
               for source, target in links]
    faults += [FailureScenario(f"relay_and_link_{source}_{target}",
                               failed_uavs=frozenset(("D3",)),
                               failed_links=frozenset(((source, target),)))
               for source, target in links if source != "D3" and target != "D3"]
    faults += [FailureScenario("roles_R1_R2", failed_roles=frozenset(("R1", "R2")),
                               failed_services=frozenset(base.services))]
    faults += [FailureScenario("authority_revoked", failed_uavs=frozenset(("D3",)),
                               revoke_bootstrap_authority=True)]
    faults += [FailureScenario(f"resource_{name}", failed_uavs=frozenset(("D3",)),
                               unavailable_resources=frozenset((name,)))
               for name in sorted(base.network.resources)]
    faults += [FailureScenario("all_relay_hosts_lost",
                               failed_uavs=frozenset(("D2", "D3", "D5")))]
    return tuple(faults)


FAMILIES = {
    "TWO_ACTIVE": (), "MAR_3": ("active",), "MAR_4": ("active", "active"),
    "WARM": ("standby",), "COLD": ("cold",), "SEED": ("seed",),
    "DISTRIBUTED_SEEDS": ("seed", "seed"),
    "DISTRIBUTED_COLD": ("cold", "cold"), "HYBRID": ("active", "seed"),
}


def probe_role_flexibility() -> dict:
    """Conditional R1/R2 restoration from one host; no simultaneous claim."""
    base, _, _, _, _, _ = _setup()
    seed = replace(base.seeds["S2"], bootstrap_roles=("R1", "R2"))
    storage = RequiredFunction("cold_storage", (EntityRef(EntityKind.INFRASTRUCTURE,
                                                       "S2_storage"),))
    standbys = {f"C2_{role}": ActiveInstance(
        replace(base.instances[role].role.on_host("D2"),
                required_functions=(*base.instances[role].role.required_functions, storage)),
        f"C2_{role}") for role in ("R1", "R2")}
    permits = AuthorityPermits(base.bootstrap_permits.permitted_role_hosts | frozenset({("R2", "D2")}))
    initial = replace(base, seeds={"S2": seed}, standbys=standbys, bootstrap_permits=permits)
    cases = {}
    for role in ("R1", "R2"):
        failed = apply_failure(initial, FailureScenario(f"{role}_process_loss",
                                                        failed_roles=frozenset((role,))))
        seed_result = apply_action(failed, Reconstruct(f"seed_{role}", "S2", role, "D2",
                                                       f"replacement_{role}", 1))
        cold_result = apply_action(failed, ActivateStandby(f"cold_{role}", role, f"C2_{role}",
                                                           cold=True))
        cases[role] = {"seed_reconstructed": seed_result.success,
                       "cold_activated": cold_result.success,
                       "seed_authorized_instance": seed_result.state.command_owners.get(role),
                       "cold_authorized_instance": cold_result.state.command_owners.get(role)}
    return {"host": "D2", "conditional_roles": ("R1", "R2"),
            "artifact_versions": {role: "deterministic-rule-v1" for role in ("R1", "R2")},
            "storage_required_bytes": 2 * POLICY_BYTES,
            "simultaneous_capacity": "not modeled; conditional alternatives only",
            "cases": cases}


def _placements(options, kinds, budget, eligible_hosts):
    return tuple(group for group in combinations(options, len(kinds))
                 if tuple(sorted(item.kind for item in group)) == tuple(sorted(kinds))
                 and all(item.host in eligible_hosts for item in group)
                 and budget.admits(group))


def _select(base, options, actions, services, design, budget, eligible_hosts,
            *, random_seed, random_placement=False):
    selected = {}
    for name, kinds in FAMILIES.items():
        choices = _placements(options, kinds, budget, eligible_hosts)
        if not choices:
            selected[name] = None
        elif random_placement and name in ("MAR_3", "SEED"):
            selected[name] = Random(random_seed).choice(choices)
        else:
            selected[name] = min(choices, key=lambda group: (
                -sum(_case(base, group, fault, actions, services)["actionable"] for fault in design),
                fsum(_case(base, group, fault, actions, services)["mission_loss"] for fault in design),
                _cost(group)["deployment_credits"], tuple(item.name for item in group)))
    return selected


def run_mar_search(*, seeds=(7, 19, 31), sample_count=18, budgets=None,
                   fixed_hosts=None):
    base, options, actions, services, design, _ = _setup()
    universe = enumerate_faults(base)
    if sample_count < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("At least two sampled faults and unique random seeds are required")
    ordered = list(universe)
    Random(2027).shuffle(ordered)
    sample = tuple(ordered[:min(sample_count, len(ordered))])
    midpoint = len(sample) // 2
    validation, held_out = sample[:midpoint], sample[midpoint:]
    budgets = budgets or (
        SearchBudget(3, POLICY_BYTES, .5, 1, .05, 64),
        SearchBudget(5, POLICY_BYTES, 2, 2, .25, 64),
        SearchBudget(8, 2 * POLICY_BYTES, 4, 2, .5, 128),
    )
    eligible = frozenset(fixed_hosts or ("D2", "D5"))
    if not eligible or not eligible <= base.network.nodes.keys():
        raise ValueError("Invalid eligible host set")
    rows = []
    for seed in seeds:
        for budget in budgets:
            selected = _select(base, options, actions, services, design, budget, eligible,
                               random_seed=seed)
            for arm, group in selected.items():
                if group is None:
                    for split, faults in (("design", design), ("validation", validation),
                                          ("held_out", held_out)):
                        for fault in faults:
                            rows.append({"seed": seed, "budget": asdict(budget), "architecture": arm,
                                         "feasible": False, "placement": [], "split": split,
                                         "scenario": fault.scenario_id, "cost": None, "outcome": None})
                    continue
                for split, faults in (("design", design), ("validation", validation),
                                      ("held_out", held_out)):
                    for fault in faults:
                        rows.append({"seed": seed, "budget": asdict(budget), "architecture": arm,
                                     "feasible": True, "placement": [item.name for item in group],
                                     "split": split, "scenario": fault.scenario_id,
                                     "cost": _cost(group),
                                     "outcome": _case(base, group, fault, actions, services)})
    report = {"label": "BOUNDED SYNTHETIC FIVE-UAV SEARCH",
            "universe_count": len(universe), "universe": [fault.scenario_id for fault in universe],
            "sample_count": len(sample), "sampling_seed": 2027,
            "excluded_from_sample": [fault.scenario_id for fault in ordered[len(sample):]],
            "design": [fault.scenario_id for fault in design],
            "validation": [fault.scenario_id for fault in validation],
            "held_out": [fault.scenario_id for fault in held_out],
            "placement_eligible_hosts": sorted(eligible),
            "multi_role_probe": probe_role_flexibility(),
            "seeds": list(seeds), "budgets": [asdict(budget) for budget in budgets],
            "rows": rows,
            "comparison_validity": {
                "fully_delivered_local_information": False,
                "rankable_architectural_pairs": 0,
                "reason": "Active task reports use instantaneous projected snapshot evidence; only heartbeat delivery is timed. Replacement follow-ups are predeclared attempts rather than a delivered-message replanning loop.",
                "scope": "All recovery-outcome contrasts are exploratory diagnostics until the common delivered-task evidence path is implemented."},
            "not_explored": ["low CPU execution dynamics", "policy-transfer bandwidth and delay",
                             "failure during bootstrap", "repeated sequential failures",
                             "multi-role policy images", "larger two-swarm topology",
                             "actual distributed authority", "ns-3 communication traces",
                             "fully delivered task observations for all roles"]}
    return report


def summarize_search(report: dict) -> dict:
    matched = {}
    for row in report["rows"]:
        if row["split"] not in ("validation", "held_out"):
            continue
        key = (row["seed"], tuple(row["budget"].values()), row["split"], row["scenario"])
        matched.setdefault(key, {})[row["architecture"]] = row
    categories = {name: [] for name in ("seeds_lower_loss", "mar_lower_loss", "equivalent_loss",
                                       "both_unresolved", "seed_budget_only", "mar_budget_only",
                                       "cold_matches_seed_loss", "hybrid_lower_loss")}
    for key, arms in matched.items():
        seed = arms.get("SEED")
        mar = arms.get("MAR_3")
        cold = arms.get("COLD")
        hybrid = arms.get("HYBRID")
        label = {"seed": key[0], "budget": key[1], "split": key[2], "scenario": key[3]}
        if seed is None or mar is None:
            continue
        if seed["feasible"] and not mar["feasible"]:
            categories["seed_budget_only"].append(label)
        elif mar["feasible"] and not seed["feasible"]:
            categories["mar_budget_only"].append(label)
        elif seed["feasible"] and mar["feasible"]:
            seed_out, mar_out = seed["outcome"], mar["outcome"]
            if not seed_out["mission_restored"] and not mar_out["mission_restored"]:
                categories["both_unresolved"].append(label)
            if seed_out["mission_loss"] < mar_out["mission_loss"] - 1e-9:
                categories["seeds_lower_loss"].append(label)
            elif mar_out["mission_loss"] < seed_out["mission_loss"] - 1e-9:
                categories["mar_lower_loss"].append(label)
            else:
                categories["equivalent_loss"].append(label)
        if seed["feasible"] and cold is not None and cold["feasible"] and (
                seed["placement"][0][-1] == cold["placement"][0][-1] and
                abs(seed["outcome"]["mission_loss"] - cold["outcome"]["mission_loss"]) < 1e-9):
            categories["cold_matches_seed_loss"].append(label)
        if hybrid is not None and hybrid["feasible"]:
            competitors = [arm for arm in (seed, mar, cold) if arm is not None and arm["feasible"]]
            if competitors and all(hybrid["outcome"]["mission_loss"] < arm["outcome"]["mission_loss"] - 1e-9
                                   for arm in competitors):
                categories["hybrid_lower_loss"].append(label)
    expected = {}
    for seed in report["seeds"]:
        for budget in report["budgets"]:
            held = [row for row in report["rows"] if row["seed"] == seed and
                    row["budget"] == budget and row["split"] == "held_out" and row["feasible"]]
            for arm in sorted({row["architecture"] for row in held}):
                outcomes = [row["outcome"]["mission_loss"] for row in held
                            if row["architecture"] == arm]
                if outcomes:
                    mean = fsum(outcomes) / len(outcomes)
                    expected[f"seed={seed}|credits={budget['credits']}|{arm}"] = {
                        "conditional_equal_weight_loss": mean,
                        "assumed_failure_frequency_expected_loss": {
                            str(frequency): frequency * mean for frequency in (.01, .1, .5)},
                    }
    return {"matched_pairs": len(matched), "rankable_architectural_pairs": 0,
            "diagnostic_only": True, "categories": categories,
            "counts": {name: len(rows) for name, rows in categories.items()},
            "assumed_distributions": {
                "conditional": "equal weight for each held-out named fault",
                "failure_frequency": [.01, .1, .5],
                "no_fault_loss": 0,
                "source": "declared sensitivity assumptions, not measured probabilities"},
            "expected_loss_sensitivity": expected,
            "break_even": {"continuous_cpu_between_seed_and_mar": [0.01, 0.2],
                           "continuous_active_energy_between_seed_and_mar": [0, 2],
                           "failure_frequency_mission_loss": "No frequency crossover can be inferred with zero no-fault loss and fixed conditional losses; positive frequency scales each architecture's conditional loss equally.",
                           "interpretation": "Budget feasibility threshold from declared synthetic demand; not a measured hardware crossover"}}


def save_mar_search(report: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    summary = summarize_search(report)
    (output / "report.json").write_text(json.dumps({**report, "summary": summary}, indent=2,
                                               allow_nan=False), encoding="utf-8")
    with (output / "evaluations.jsonl").open("w", encoding="utf-8") as stream:
        for row in report["rows"]:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    lines = [report["label"], f"Universe {report['universe_count']} faults; sampled {report['sample_count']}; "
             f"evaluated {len(report['rows'])} configuration rows",
             "Exploratory diagnostic only: zero fully rankable architectural pairs because task reports are not delivered through the message bus.",
             f"Design: {report['design']}", f"Validation: {report['validation']}",
             f"Held out: {report['held_out']}"]
    sections = (("A. Seeds lower mission loss", "seeds_lower_loss"),
                ("B. MAR lower mission loss", "mar_lower_loss"),
                ("C. Same-host cold standby matches Seed loss", "cold_matches_seed_loss"),
                ("D. Hybrid lower mission loss", "hybrid_lower_loss"),
                ("E. Equivalent mission loss", "equivalent_loss"),
                ("F. Both unresolved", "both_unresolved"),
                ("G. Seed feasible when active MAR is budget-infeasible", "seed_budget_only"))
    for title, key in sections:
        labels = summary["categories"][key]
        lines += ["", f"{title}: {len(labels)} matched comparisons"]
        for label in labels[:8]:
            lines.append(f"  {label['split']} {label['scenario']} seed={label['seed']} budget={label['budget']}")
        if len(labels) > 8:
            lines.append(f"  ... {len(labels) - 8} more; every row is in evaluations.jsonl")
    lines += ["", "H. Unresolved architectural limitations",
              "  " + ", ".join(report["not_explored"]),
              "", "Synthetic CPU threshold: Seed/cold 0.01; one extra active agent 0.20 normalized CPU.",
              "No fault probabilities were measured. Cold/Seed matching is conditional on equal hosts and startup assumptions."]
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
