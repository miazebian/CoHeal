from pathlib import Path
from collections import defaultdict
from dataclasses import replace
from time import perf_counter
from random import Random
import csv
import json
import numpy as np
import torch

from coheal.scenarios import explainability as ex
from coheal.learning.observation import local_view, bind
from coheal.learning.qmix_networks import LocalController
from coheal.simulation.actions import (
    AssignRelay,
    ReassignTask,
    apply_action,
)

ROOT = Path("artifacts/step3b-stabilisation")
PREVIOUS = Path("artifacts/explainability-comparative-v1")
OUT = Path("artifacts/explainability-system-level-v1")

OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (7, 19, 31, 43, 59, 71, 83, 97)
COUNT = 48
SAMPLE_SIZE = 300
BOOTSTRAPS = 2000

METHODS = (
    "SHAP_only",
    "LIME_only",
    "IG_only",
    "Rule_based",
    "Graph_based",
    "Counterfactual",
    "Dependency_only",
    "Full_CoHeal",
)

torch.set_num_threads(1)
START = perf_counter()


def save_csv(name, rows):
    if not rows:
        return

    fields = list(dict.fromkeys(
        k for row in rows for k in row
    ))

    with (OUT / name).open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_json(name, value):
    (OUT / name).write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8"
    )


def load_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def action_result(state, role, command):
    return apply_action(
        state, bind(command, state, role)
    )


def blocker_codes(result):
    return {
        blocker.code
        for blocker in result.event.blockers
    }


def set_metrics(predicted, actual):
    tp = len(predicted & actual)
    fp = len(predicted - actual)
    fn = len(actual - predicted)

    return tp, fp, fn


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else None
    )

    return precision, recall, f1


def is_task_command(command):
    return isinstance(
        command, (AssignRelay, ReassignTask)
    )


def ground_truth(state, role, commands, busy):
    """
    Independent reference from the true simulator state.

    Rejection codes are immediate rejection reasons,
    not necessarily an exhaustive causal diagnosis.
    """

    instance = state.instances[role]

    authorized = (
        state.command_owners.get(role)
        == instance.instance_id
    )

    prerequisites = ex._functions(
        instance.role, state.network
    )

    unmet = {
        name for name, ok in prerequisites.items()
        if not ok
    }

    blockers = set()
    feasible = set()

    for index, command in enumerate(commands, 1):

        if not authorized:
            blockers.add((index, "authority"))
            continue

        if busy:
            blockers.add((index, "busy"))
            continue

        if unmet:
            for name in unmet:
                blockers.add(
                    (index, "prerequisite:" + name)
                )
            continue

        if (
            is_task_command(command)
            and state.service_up(command.task_id)
        ):
            blockers.add((index, "task_up"))
            continue

        result = action_result(
            state, role, command
        )

        if result.success:
            feasible.add(index)
        else:
            for code in blocker_codes(result):
                blockers.add((index, code))

    return blockers, feasible, unmet


def local_reasoning(
    view, role, commands, authorized, busy,
    mode
):
    """
    All explanation methods use the same local view.
    No true simulator state is accepted here.
    """

    state = view.projected

    prerequisites = ex._functions(
        state.instances[role].role,
        state.network
    )

    unmet = {
        name for name, ok in prerequisites.items()
        if not ok
    }

    blockers = set()
    feasible = set()
    unknown = set()

    for index, command in enumerate(commands, 1):

        if not authorized:
            blockers.add((index, "authority"))
            continue

        if busy:
            blockers.add((index, "busy"))
            continue

        if mode == "Rule_based":

            # Simple explicit-condition explanation.
            if view.operational == 0:
                blockers.add(
                    (index, "prerequisite:host")
                )
                continue

            if view.operational != 1:
                unknown.add(index)
                continue

            if is_task_command(command):
                status = view.task_status.get(
                    command.task_id
                )

                if status is True:
                    blockers.add((index, "task_up"))
                    continue

                if status is None:
                    unknown.add(index)
                    continue

            # This baseline does not use the detailed
            # dependency or action-validation engine.
            feasible.add(index)
            continue

        if mode == "Graph_based":

            # Dependency-graph prerequisite reasoning.
            if unmet:
                if view.operational == -1:
                    unknown.add(index)
                else:
                    for name in unmet:
                        blockers.add(
                            (index, "prerequisite:" + name)
                        )
                continue

            if is_task_command(command):
                status = view.task_status.get(
                    command.task_id
                )

                if status is True:
                    blockers.add((index, "task_up"))
                    continue

                if status is None:
                    unknown.add(index)
                    continue

            feasible.add(index)
            continue

        # Detailed dependency reasoning used by CoHeal.
        if view.operational != 1:

            if view.operational == -1:
                unknown.add(index)
            else:
                for name in unmet:
                    blockers.add(
                        (index, "prerequisite:" + name)
                    )

            continue

        if is_task_command(command):

            status = view.task_status.get(
                command.task_id
            )

            if status is True:
                blockers.add((index, "task_up"))
                continue

            if status is None:
                unknown.add(index)
                continue

        result = action_result(
            state, role, command
        )

        if result.success:
            feasible.add(index)
        else:
            for blocker in result.event.blockers:

                if blocker.unknown:
                    unknown.add(index)
                else:
                    blockers.add(
                        (index, blocker.code)
                    )

    return blockers, feasible, unknown


def interventions(state):
    """
    Isolated, hypothetical interventions on copies.

    These are diagnostic state changes, not claims
    that physical repair is immediately possible.
    """

    for node, item in state.network.nodes.items():

        if not item.operational:

            nodes = dict(state.network.nodes)

            nodes[node] = replace(
                item, operational=True
            )

            yield (
                ("restore_node", node),
                replace(
                    state,
                    network=replace(
                        state.network,
                        nodes=nodes
                    )
                )
            )

    for key, amount in state.budgets.items():

        if key[1] == "energy":

            budgets = dict(state.budgets)
            budgets[key] = amount + 10

            yield (
                ("increase_energy", key),
                replace(state, budgets=budgets)
            )


def apply_intervention(state, intervention):

    kind, target = intervention

    if kind == "restore_node":

        if target not in state.network.nodes:
            return None

        nodes = dict(state.network.nodes)

        nodes[target] = replace(
            nodes[target], operational=True
        )

        return replace(
            state,
            network=replace(
                state.network, nodes=nodes
            )
        )

    if kind == "increase_energy":

        if target not in state.budgets:
            return None

        budgets = dict(state.budgets)
        budgets[target] += 10

        return replace(state, budgets=budgets)

    return None


def counterfactual_explanation(
    view, role, commands, authorized, busy
):

    state = view.projected

    proposals = []
    feasible = set()
    unknown = set()

    if busy or not authorized:
        return set(), feasible, unknown, proposals

    for index, command in enumerate(commands, 1):

        if is_task_command(command):

            status = view.task_status.get(
                command.task_id
            )

            if status is not False:
                if status is None:
                    unknown.add(index)
                continue

        original = action_result(
            state, role, command
        )

        if original.success:
            feasible.add(index)
            continue

        for intervention, changed in interventions(state):

            result = action_result(
                changed, role, command
            )

            if result.success:

                proposals.append(
                    (index, intervention)
                )

                # Retain at most one intervention
                # per action for bounded runtime.
                break

    # Counterfactuals are scored as interventions,
    # not automatically converted to rejection codes.
    return set(), feasible, unknown, proposals


def validate_counterfactuals(
    truth, role, commands, proposals, busy
):

    valid = 0

    for index, intervention in proposals:

        if busy:
            continue

        command = commands[index - 1]

        if (
            is_task_command(command)
            and truth.service_up(command.task_id)
        ):
            continue

        original = action_result(
            truth, role, command
        )

        if original.success:
            continue

        changed = apply_intervention(
            truth, intervention
        )

        if changed is None:
            continue

        if action_result(
            changed, role, command
        ).success:
            valid += 1

    return valid


print("=" * 80)
print("COHEAL SYSTEM-LEVEL EXPLAINABILITY")
print("Frozen policies - no training")
print("=" * 80)

previous_rows = load_csv(
    PREVIOUS / "attribution_raw.csv"
)

previous_lookup = {}

for row in previous_rows:

    key = (
        row["suite"],
        int(row["seed"]),
        row["case"],
        int(row["step"]),
        row["role"],
        row["method"]
    )

    previous_lookup[key] = row

selected = {
    key[:5] for key in previous_lookup
}

assert len(selected) == SAMPLE_SIZE, (
    f"Expected {SAMPLE_SIZE} decisions, "
    f"found {len(selected)}"
)

print("Loaded paired attribution decisions:", len(selected))

rows = []
examples = []
matched = set()

ATTRIBUTION_METHODS = {
    "SHAP_only": "SHAP",
    "LIME_only": "LIME",
    "IG_only": "Integrated_Gradients",
    "Full_CoHeal": "SHAP",
}


def evaluate_decision(
    env, parent, seed, case_name, step, role
):

    key = (parent, seed, case_name, step, role)

    global_state = env.get_global_state(
        include_history=False
    )

    truth = global_state["snapshot"]
    view = local_view(truth, role)

    commands = tuple(env._catalog[role])

    authorized = (
        truth.command_owners.get(role)
        == truth.instances[role].instance_id
    )

    busy = any(
        ("role", role) in work.locks
        for work in global_state["pending"]
    )

    actual_blockers, actual_feasible, actual_unmet = (
        ground_truth(
            truth, role, commands, busy
        )
    )

    matched.add(key)

    for method in METHODS:

        t0 = perf_counter()

        proposals = []
        predicted = set()
        feasible = set()
        unknown = set()

        if method in (
            "Rule_based",
            "Graph_based",
            "Dependency_only",
            "Full_CoHeal"
        ):

            predicted, feasible, unknown = (
                local_reasoning(
                    view,
                    role,
                    commands,
                    authorized,
                    busy,
                    method
                )
            )

        elif method == "Counterfactual":

            predicted, feasible, unknown, proposals = (
                counterfactual_explanation(
                    view,
                    role,
                    commands,
                    authorized,
                    busy
                )
            )

        operational_ms = (
            perf_counter() - t0
        ) * 1000

        # Attribution-only methods do not emit
        # explicit operational rejection codes.
        operational_supported = method not in (
            "SHAP_only",
            "LIME_only",
            "IG_only"
        )

        tp, fp, fn = set_metrics(
            predicted, actual_blockers
        )

        alt_tp, alt_fp, alt_fn = set_metrics(
            feasible, actual_feasible
        )

        valid_cf = validate_counterfactuals(
            truth, role, commands,
            proposals, busy
        )

        attr = None

        if method in ATTRIBUTION_METHODS:

            attr = previous_lookup[
                key + (
                    ATTRIBUTION_METHODS[method],
                )
            ]

        attribution_ms = (
            float(attr["latency_ms"])
            if attr else 0.0
        )

        row = {
            "suite": parent,
            "seed": seed,
            "case": case_name,
            "step": step,
            "role": role,
            "method": method,

            "blocker_tp": tp,
            "blocker_fp": fp,
            "blocker_fn": fn,

            "alternative_tp": alt_tp,
            "alternative_fp": alt_fp,
            "alternative_fn": alt_fn,

            "unknown_actions": len(unknown),
            "total_actions": len(commands),

            "counterfactual_proposals": len(proposals),
            "counterfactual_valid": valid_cf,

            "operational_supported": operational_supported,

            "faithfulness_k5": (
                float(attr["deletion_k5"])
                if attr else None
            ),

            "attribution_stability": (
                float(attr["stability_spearman"])
                if attr else None
            ),

            "attribution_robustness": (
                float(attr["perturbation_spearman"])
                if attr else None
            ),

            "operational_latency_ms": operational_ms,
            "attribution_latency_ms": attribution_ms,

            "combined_latency_estimate_ms": (
                operational_ms + attribution_ms
            )
        }

        rows.append(row)

        examples.append({
            "decision": list(key),
            "method": method,
            "actual_blockers": sorted(actual_blockers),
            "predicted_blockers": sorted(predicted),
            "actual_feasible": sorted(actual_feasible),
            "predicted_feasible": sorted(feasible),
            "unknown_actions": sorted(unknown),
            "counterfactuals": proposals,
            "valid_counterfactuals": valid_cf
        })


def replay(env, network, evaluation_seed,
           parent, seed, case_name):

    observations = env.reset()
    masks = env.get_available_actions()

    controllers = {
        role: LocalController(
            network, index,
            evaluation_seed + index
        )
        for index, role in enumerate(ex.ROLES)
    }

    previous_instances = {}
    step = 0
    done = False

    while not done:

        instances = {
            role: env.get_local_instance_id(role)
            for role in ex.ROLES
        }

        for role in ex.ROLES:

            if instances[role] != previous_instances.get(role):
                controllers[role].restore_instance(
                    instances[role]
                )

        previous_instances = instances

        joint = {}

        for role in ex.ROLES:

            key = (
                parent, seed, case_name,
                step, role
            )

            if key in selected:

                evaluate_decision(
                    env, parent, seed,
                    case_name, step, role
                )

            joint[role] = controllers[role].select(
                observations[role],
                masks[role]
            )

        observations, _, done, masks = env.step(
            joint
        )

        step += 1


for parent in ("c1", "d"):

    _, cases = ex.reserved_cases(
        parent, COUNT
    )

    for seed in SEEDS:

        required_cases = {
            key[2] for key in selected
            if key[0] == parent
            and key[1] == seed
        }

        if not required_cases:
            continue

        network, opts, spec, splits = (
            ex.load_policy(ROOT, parent, seed)
        )

        print(
            f"Replaying {parent}, seed {seed}, "
            f"{len(required_cases)} cases",
            flush=True
        )

        for case in cases:

            if case.name not in required_cases:
                continue

            env = case.environment(**opts)

            replay(
                env, network,
                spec.evaluation_seed,
                parent, seed, case.name
            )

        print(
            f"Matched decisions: "
            f"{len(matched)}/{len(selected)}",
            flush=True
        )

        save_csv("system_level_raw.csv", rows)

assert matched == selected, (
    f"Missing decisions: {selected - matched}"
)

assert len(rows) == SAMPLE_SIZE * len(METHODS)

save_csv("system_level_raw.csv", rows)
save_json("explanation_examples.json", examples)


def summarize(subset):

    def total(field):
        return sum(r[field] for r in subset)

    bp, br, bf = prf(
        total("blocker_tp"),
        total("blocker_fp"),
        total("blocker_fn")
    )

    ap, ar, af = prf(
        total("alternative_tp"),
        total("alternative_fp"),
        total("alternative_fn")
    )

    cf_count = total("counterfactual_proposals")
    cf_valid = total("counterfactual_valid")

    faith = [
        r["faithfulness_k5"] for r in subset
        if r["faithfulness_k5"] is not None
    ]

    return {
        "decisions": len(subset),

        "blocker_precision": bp,
        "blocker_recall": br,
        "blocker_f1": bf,

        "alternative_precision": ap,
        "alternative_recall": ar,
        "alternative_f1": af,

        "unknown_action_rate": (
            total("unknown_actions")
            / total("total_actions")
        ),

        "counterfactual_proposals": cf_count,
        "counterfactual_valid": cf_valid,

        "counterfactual_validity": (
            cf_valid / cf_count
            if cf_count else None
        ),

        "faithfulness_k5": (
            float(np.mean(faith))
            if faith else None
        ),

        "mean_operational_latency_ms": float(
            np.mean([
                r["operational_latency_ms"]
                for r in subset
            ])
        ),

        "mean_combined_latency_estimate_ms": float(
            np.mean([
                r["combined_latency_estimate_ms"]
                for r in subset
            ])
        )
    }


summary = []

for method in METHODS:

    subset = [
        r for r in rows
        if r["method"] == method
    ]

    summary.append({
        "method": method,
        **summarize(subset)
    })

save_csv("system_level_summary.csv", summary)

# Paired cluster bootstrap.
# Resample training seeds while preserving
# matched decisions across methods.

lookup = defaultdict(list)

for row in rows:
    lookup[(row["method"], row["seed"])].append(row)

rng = np.random.default_rng(20261215)

draws = rng.choice(
    SEEDS,
    size=(BOOTSTRAPS, len(SEEDS)),
    replace=True
)

paired = []

for method in METHODS:

    if method == "Full_CoHeal":
        continue

    for metric in (
        "blocker_f1",
        "alternative_f1",
        "faithfulness_k5"
    ):

        a = next(
            r[metric] for r in summary
            if r["method"] == "Full_CoHeal"
        )

        b = next(
            r[metric] for r in summary
            if r["method"] == method
        )

        if a is None or b is None:
            continue

        effects = []

        for draw in draws:

            full_rows = [
                row
                for seed in draw
                for row in lookup[
                    ("Full_CoHeal", int(seed))
                ]
            ]

            baseline_rows = [
                row
                for seed in draw
                for row in lookup[
                    (method, int(seed))
                ]
            ]

            full = summarize(full_rows)[metric]
            baseline = summarize(baseline_rows)[metric]

            if full is not None and baseline is not None:
                effects.append(full - baseline)

        if not effects:
            continue

        lo, hi = np.percentile(
            effects, [2.5, 97.5]
        )

        paired.append({
            "proposed": "Full_CoHeal",
            "baseline": method,
            "metric": metric,
            "effect": a - b,
            "ci95_lower": float(lo),
            "ci95_upper": float(hi),
            "ci_excludes_zero": bool(
                lo > 0 or hi < 0
            )
        })

save_csv("paired_comparisons.csv", paired)

# Figures

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

for metric in (
    "blocker_precision",
    "blocker_recall",
    "blocker_f1",
    "alternative_precision",
    "alternative_recall",
    "alternative_f1",
    "faithfulness_k5",
    "mean_combined_latency_estimate_ms"
):

    valid = [
        r for r in summary
        if r[metric] is not None
    ]

    if not valid:
        continue

    plt.figure(figsize=(10, 5))

    plt.bar(
        [r["method"] for r in valid],
        [r[metric] for r in valid]
    )

    plt.ylabel(metric.replace("_", " "))
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIG / f"{metric}.png",
        dpi=300
    )

    plt.close()


limitations = [
    "Rule-based and graph-based methods are custom reference baselines.",
    "Attribution-only methods do not emit explicit rejection codes.",
    "Full CoHeal and dependency-only share operational reasoning.",
    "Immediate simulator rejection codes are not exhaustive causal blockers.",
    "Counterfactual interventions are limited to node status and energy.",
    "Hypothetical interventions are not physical repair plans.",
    "Combined latency is an estimate using previously measured attribution latency.",
    "Confidence intervals are exploratory and pointwise.",
    "No human interpretability study was performed.",
    "Unknown-state handling is measured as abstention frequency, not calibrated accuracy."
]

save_json("protocol.json", {
    "training_seeds": list(SEEDS),
    "decisions": SAMPLE_SIZE,
    "methods": list(METHODS),
    "training": False,
    "ground_truth": "True simulator state and action validation",
    "explanation_input": "Projected local state",
    "bootstrap_replicates": BOOTSTRAPS,
    "limitations": limitations
})

report = [
    "# CoHeal system-level explainability",
    "",
    "| Method | Blocker F1 | Alternative F1 | Faithfulness |",
    "|---|---:|---:|---:|"
]


def fmt(value):
    return "N/A" if value is None else f"{value:.6f}"


for row in summary:

    report.append(
        f"| {row['method']} | "
        f"{fmt(row['blocker_f1'])} | "
        f"{fmt(row['alternative_f1'])} | "
        f"{fmt(row['faithfulness_k5'])} |"
    )

report += ["", "## Limitations", ""]
report += ["- " + item for item in limitations]

(OUT / "report.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

completion = {
    "status": "complete",
    "matched_decisions": len(matched),
    "methods": len(METHODS),
    "evaluations": len(rows),
    "training_performed": False,
    "execution_minutes": (
        perf_counter() - START
    ) / 60
}

save_json("completion.json", completion)

print("\n" + "=" * 80)
print("SYSTEM-LEVEL EXPLAINABILITY COMPLETED")
print(json.dumps(completion, indent=2))

for row in summary:
    print(json.dumps(row))

print("\nResults:", OUT.resolve())
print("=" * 80)


