from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from coheal.scenarios import explainability as ex
from coheal.learning.observation import local_view, bind
from coheal.simulation.actions import ReassignTask, apply_action
from explainability_claim_validation import (
    oracle_functions,
    oracle_reassign,
    local_reassign,
)

START = time.perf_counter()
ROOT = Path("artifacts/step3b-stabilisation")
SRC = Path("artifacts/explainability-claims-v1")
COMP = Path("artifacts/explainability-comparative-v1")
SYSTEM = Path("artifacts/explainability-system-level-v1")
OUT = Path("artifacts/explainability-final-audit-v1")
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(1)
SEEDS = (7, 19, 31, 43, 59, 71, 83, 97)
SUITES = ("c1", "d")
RNG = np.random.default_rng(20261206)

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def dump(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, indent=2, default=str),
        encoding="utf8"
    )

def yes(x):
    return str(x).lower() == "true"

def key(r):
    return (
        r["suite"], int(r["seed"]), r["case"],
        int(r["step"]), r["role"]
    )

print("=" * 75)
print("COHEAL FINAL EXPLAINABILITY AUDIT")
print("No training. No checkpoint modifications.")
print("=" * 75)

raw = read(SRC / "raw.csv")
transfers = read(SRC / "selected_transfers.csv")
health = read(SRC / "health_fixtures.csv")
original_summary = read(SRC / "summary.csv")

# ---------------------------------------------------------
# 1. Confidence interval and paired statistical audit
# ---------------------------------------------------------

print("\n[1/6] Statistical audit", flush=True)

groups = defaultdict(list)

for r in raw:
    groups[r["kind"], r["method"]].append(r)

summary = []
seed_summary = []

for (kind, method), rows in groups.items():
    n = len(rows)
    correct = sum(yes(r["correct"]) for r in rows)
    unknown = sum(yes(r["unknown"]) for r in rows)
    wrong = n - correct - unknown

    per_seed = defaultdict(list)
    for r in rows:
        per_seed[int(r["seed"])].append(r)

    seed_values = []

    for seed, rr in sorted(per_seed.items()):
        accuracy = sum(yes(r["correct"]) for r in rr) / len(rr)
        seed_values.append(accuracy)
        seed_summary.append({
            "kind": kind,
            "method": method,
            "seed": seed,
            "n": len(rr),
            "accuracy": accuracy,
        })

    summary.append({
        "kind": kind,
        "method": method,
        "n": n,
        "correct": correct,
        "incorrect": wrong,
        "unknown": unknown,
        "accuracy": correct / n,
        "coverage": (n - unknown) / n,
        "known_accuracy": correct / (n - unknown)
            if n > unknown else None,
        "seed_accuracy_min": min(seed_values),
        "seed_accuracy_max": max(seed_values),
        "seed_accuracy_std": float(np.std(seed_values)),
    })

write("final_accuracy_summary.csv", summary)
write("per_seed_accuracy.csv", seed_summary)

comparisons = [
    ("agent_prerequisite", "host_only"),
    ("reassignment_preflight", "assignment_only"),
]

paired = []

for kind, baseline in comparisons:
    counts = defaultdict(lambda: [0, 0, 0, 0])

    for r in raw:
        if r["kind"] != kind:
            continue

        k = (r["suite"], r["case"])

        if r["method"] == "dependency_adapter":
            counts[k][0] += yes(r["correct"])
            counts[k][1] += 1
        elif r["method"] == baseline:
            counts[k][2] += yes(r["correct"])
            counts[k][3] += 1

    assert all(v[1] == v[3] for v in counts.values())

    samples = []

    for suite in SUITES:
        arr = np.array([
            v for k, v in sorted(counts.items())
            if k[0] == suite
        ], dtype=float)

        indices = RNG.integers(
            0, len(arr), size=(10000, len(arr))
        )
        samples.append(arr[indices].sum(axis=1))

    boot = sum(samples)
    delta = boot[:, 0] / boot[:, 1] - boot[:, 2] / boot[:, 3]
    total = np.array(list(counts.values())).sum(axis=0)
    effect = total[0] / total[1] - total[2] / total[3]
    lo, hi = np.percentile(delta, [2.5, 97.5])

    result = {
        "kind": kind,
        "baseline": baseline,
        "scenario_clusters": len(counts),
        "bootstrap_samples": 10000,
        "improvement_pp": float(effect * 100),
        "ci_low_pp": float(lo * 100),
        "ci_high_pp": float(hi * 100),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "scope": "Scenario-cluster bootstrap conditional on tested policies",
    }

    paired.append(result)
    print(result, flush=True)

write("paired_scenario_bootstrap.csv", paired)

# ---------------------------------------------------------
# 2. Localize incorrect assessments and missing transfers
# ---------------------------------------------------------

print("\n[2/6] Localizing discrepancies", flush=True)

errors = [
    r for r in raw
    if r["method"] == "dependency_adapter"
    and not yes(r["correct"])
    and not yes(r["unknown"])
]

missing = [
    r for r in transfers
    if not yes(r["assignment_observed"])
]

write("incorrect_assessments.csv", errors)
write("unobserved_transfers.csv", missing)

error_groups = Counter(
    (r["suite"], r["case"], r["role"],
     r["predicted"], r["actual"])
    for r in errors
)

write("error_groups.csv", [
    {
        "suite": k[0],
        "case": k[1],
        "role": k[2],
        "predicted": k[3],
        "actual": k[4],
        "count": n,
    }
    for k, n in error_groups.items()
])

print("Incorrect definite assessments:", len(errors))
print("Unobserved transfers:", len(missing))

error_keys = {key(r) for r in errors}
missing_keys = {key(r) for r in missing}

# ---------------------------------------------------------
# 3. Targeted diagnostic replay
# ---------------------------------------------------------

print("\n[3/6] Replaying affected scenarios", flush=True)

diagnostics = []
transfer_diagnostics = []
replayed = set()

def actor_details(s, role):
    i = s.instances[role]
    return {
        "instance_id": i.instance_id,
        "host": i.role.host,
        "enabled": i.role.enabled,
        "command_owner": s.command_owners.get(role),
        "prerequisites": oracle_functions(i.role, s.network),
    }

for suite in SUITES:
    _, cases = ex.reserved_cases(suite, 48)

    for seed in SEEDS:
        targets = {
            k[2] for k in error_keys | missing_keys
            if k[0] == suite and k[1] == seed
        }

        if not targets:
            continue

        net, opts, spec, splits = ex.load_policy(
            ROOT, suite, seed
        )

        for case in cases:
            if case.name not in targets:
                continue

            env = case.environment(**opts)
            obs = env.reset()
            masks = env.get_available_actions()

            controllers = {
                r: ex.LocalController(
                    net, i, spec.evaluation_seed + i
                )
                for i, r in enumerate(ex.ROLES)
            }

            previous = {}
            step = 0
            done = False
            episode_transfers = []

            while not done:
                state = env.get_global_state(
                    include_history=False
                )["snapshot"]

                joint = {}
                pending = []

                for role in ex.ROLES:
                    k = (suite, seed, case.name, step, role)
                    instance = env.get_local_instance_id(role)

                    if previous.get(role) != instance:
                        controllers[role].restore_instance(instance)

                    previous[role] = instance
                    view = local_view(state, role)

                    if k in error_keys:
                        for idx, command in enumerate(
                            env._catalog[role], 1
                        ):
                            if not isinstance(command, ReassignTask):
                                continue

                            predicted = local_reassign(
                                view, role, command
                            )
                            actual = oracle_reassign(
                                state, role, command
                            )

                            if predicted == actual or predicted == "unknown":
                                continue

                            local_result = apply_action(
                                view.projected,
                                bind(command, view.projected, role)
                            )

                            true_result = apply_action(
                                state, bind(command, state, role)
                            )

                            diagnostics.append({
                                "suite": suite,
                                "seed": seed,
                                "case": case.name,
                                "step": step,
                                "role": role,
                                "action_index": idx,
                                "task": command.task_id,
                                "receiver": command.new_role_id,
                                "predicted": predicted,
                                "oracle": actual,
                                "native_true_success": true_result.success,
                                "native_local_success": local_result.success,
                                "true_blockers": [
                                    b.code for b in true_result.event.blockers
                                ],
                                "local_blockers": [
                                    b.code for b in local_result.event.blockers
                                ],
                                "reporters": sorted(view.reporters),
                                "issuer_true": actor_details(state, role),
                                "issuer_local": actor_details(
                                    view.projected, role
                                ),
                                "receiver_true": actor_details(
                                    state, command.new_role_id
                                ),
                                "receiver_local": actor_details(
                                    view.projected, command.new_role_id
                                ),
                            })

                    action = controllers[role].select(
                        obs[role], masks[role]
                    )
                    joint[role] = action

                    if k in missing_keys:
                        command = (
                            env._catalog[role][action - 1]
                            if action else None
                        )

                        if isinstance(command, ReassignTask):
                            pending.append({
                                "suite": suite,
                                "seed": seed,
                                "case": case.name,
                                "step": step,
                                "role": role,
                                "task": command.task_id,
                                "receiver": command.new_role_id,
                                "action_index": action,
                                "joint_actions": None,
                                "assignment_history": [],
                            })

                event_start = len(env._events)

                obs, _, done, masks = env.step(joint)

                after = env.get_global_state(
                    include_history=False
                )["snapshot"]

                for item in pending:
                    item["joint_actions"] = dict(joint)
                    item["step_events"] = env._events[event_start:]
                    item["event_start"] = event_start
                    episode_transfers.append(item)

                for item in episode_transfers:
                    assigned = after.services[
                        item["task"]
                    ].task.responsible_role_ids

                    item["assignment_history"].append({
                        "step": step + 1,
                        "assigned_roles": sorted(assigned),
                        "target_observed": assigned == frozenset({
                            item["receiver"]
                        }),
                    })

                step += 1

            for item in episode_transfers:
                item["later_events"] = env._events[
                    item["event_start"]:
                ]
                item["ever_observed_after_selection"] = any(
                    x["target_observed"]
                    for x in item["assignment_history"]
                )
                transfer_diagnostics.append(item)

            replayed.add((suite, seed, case.name))
            print("Replayed:", suite, seed, case.name, flush=True)

dump("reassignment_error_diagnostics.json", diagnostics)
dump("transfer_execution_diagnostics.json", transfer_diagnostics)

write("reassignment_error_diagnostics.csv", diagnostics)

print("Reproduced reassignment discrepancies:", len(diagnostics))
print("Reproduced unobserved transfer selections:",
      len(transfer_diagnostics))

# ---------------------------------------------------------
# 4. Attribution replay consistency
# ---------------------------------------------------------

print("\n[4/6] Attribution replay consistency", flush=True)

attribution = read(COMP / "attribution_raw.csv")
target_keys = {
    key(r) for r in attribution if r["method"] == "SHAP"
}

consistency = []

for suite in SUITES:
    _, cases = ex.reserved_cases(suite, 48)

    for seed in SEEDS:
        required = {
            k[2] for k in target_keys
            if k[0] == suite and k[1] == seed
        }

        if not required:
            continue

        net, opts, spec, splits = ex.load_policy(
            ROOT, suite, seed
        )

        for case in cases:
            if case.name not in required:
                continue

            env1 = case.environment(**opts)

            _, candidates, _ = ex.traced_episode(
                env1, net, spec.evaluation_seed,
                record_decisions=True
            )

            reference = {
                (
                    int(c["step"]),
                    ex.ROLES[c["role"]]
                ): c
                for c in candidates
            }

            env2 = case.environment(**opts)
            obs = env2.reset()
            masks = env2.get_available_actions()

            controllers = {
                r: ex.LocalController(
                    net, i, spec.evaluation_seed + i
                )
                for i, r in enumerate(ex.ROLES)
            }

            previous = {}
            step = 0
            done = False

            while not done:
                joint = {}

                for role in ex.ROLES:
                    instance = env2.get_local_instance_id(role)

                    if previous.get(role) != instance:
                        controllers[role].restore_instance(instance)

                    previous[role] = instance

                    action = controllers[role].select(
                        obs[role], masks[role]
                    )
                    joint[role] = action

                    k = (suite, seed, case.name, step, role)

                    if k not in target_keys:
                        continue

                    ref = reference.get((step, role))

                    if ref is None:
                        consistency.append({
                            "suite": suite,
                            "seed": seed,
                            "case": case.name,
                            "step": step,
                            "role": role,
                            "reference_found": False,
                            "observation_equal": False,
                            "chosen_action_equal": False,
                        })
                        continue

                    a = np.asarray(
                        ref["observation"], dtype=np.float32
                    )
                    b = np.asarray(
                        obs[role], dtype=np.float32
                    )

                    same_shape = a.shape == b.shape

                    consistency.append({
                        "suite": suite,
                        "seed": seed,
                        "case": case.name,
                        "step": step,
                        "role": role,
                        "reference_found": True,
                        "observation_equal": bool(
                            same_shape and np.array_equal(a, b)
                        ),
                        "max_absolute_difference": float(
                            np.max(np.abs(a - b))
                        ) if same_shape else None,
                        "chosen_action_equal": int(ref["chosen"]) == action,
                    })

                obs, _, done, masks = env2.step(joint)
                step += 1

        print("Consistency checked:", suite, seed, flush=True)

write("attribution_replay_consistency.csv", consistency)

# ---------------------------------------------------------
# 5. Publication tables and figures
# ---------------------------------------------------------

print("\n[5/6] Generating publication outputs", flush=True)

for kind, baseline in comparisons:
    rr = [
        r for r in summary
        if r["kind"] == kind
        and r["method"] in ("dependency_adapter", baseline)
    ]

    rr.sort(key=lambda r: r["method"] == "dependency_adapter")

    labels = [
        "CoHeal" if r["method"] == "dependency_adapter"
        else baseline.replace("_", " ").title()
        for r in rr
    ]

    correct = np.array([
        100 * r["correct"] / r["n"] for r in rr
    ])
    incorrect = np.array([
        100 * r["incorrect"] / r["n"] for r in rr
    ])
    unknown = np.array([
        100 * r["unknown"] / r["n"] for r in rr
    ])

    fig, ax = plt.subplots(figsize=(6, 3.5))

    ax.bar(labels, correct, label="Correct", color="#377eb8")
    ax.bar(
        labels, incorrect, bottom=correct,
        label="Incorrect", color="#e41a1c"
    )
    ax.bar(
        labels, unknown, bottom=correct + incorrect,
        label="Unknown", color="#999999"
    )

    ax.set_ylabel("Assessment records (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=3, frameon=False)

    fig.tight_layout()
    fig.savefig(OUT / (kind + "_outcomes.png"), dpi=300)
    fig.savefig(OUT / (kind + "_outcomes.pdf"))
    plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.5))

effects = np.array([r["improvement_pp"] for r in paired])
lower = np.array([r["ci_low_pp"] for r in paired])
upper = np.array([r["ci_high_pp"] for r in paired])

ax.errorbar(
    effects, np.arange(len(paired)),
    xerr=[effects - lower, upper - effects],
    fmt="o", capsize=5
)
ax.axvline(0, linestyle="--", color="gray")
ax.set_yticks(
    np.arange(len(paired)),
    ["Agent prerequisites", "Reassignment feasibility"]
)
ax.set_xlabel("Accuracy improvement (percentage points)")
fig.tight_layout()
fig.savefig(OUT / "paired_improvements.png", dpi=300)
fig.savefig(OUT / "paired_improvements.pdf")
plt.close(fig)

for source, filename in [
    (COMP, "attribution_summary.csv"),
    (SYSTEM, "system_level_summary.csv"),
    (COMP, "explanation_ablation.csv"),
]:
    path = source / filename
    if path.exists():
        write(filename, read(path))

# ---------------------------------------------------------
# 6. Final report
# ---------------------------------------------------------

print("\n[6/6] Final audit report", flush=True)

report = {
    "status": "complete",
    "original_records": len(raw),
    "incorrect_definite_assessments": len(errors),
    "reproduced_reassignment_discrepancies": len(diagnostics),
    "replayed_episodes": len(replayed),
    "native_global_preflight_accepts_discrepancy": sum(
        bool(r["native_true_success"]) for r in diagnostics
    ),
    "native_global_preflight_rejects_discrepancy": sum(
        not r["native_true_success"] for r in diagnostics
    ),
    "original_unobserved_transfers": len(missing),
    "reproduced_unobserved_transfers": len(transfer_diagnostics),
    "later_assignment_observed": sum(
        r["ever_observed_after_selection"]
        for r in transfer_diagnostics
    ),
    "attribution_target_decisions": len(target_keys),
    "attribution_replay_records": len(consistency),
    "identical_observations": sum(
        r["observation_equal"] for r in consistency
    ),
    "identical_selected_actions": sum(
        r["chosen_action_equal"] for r in consistency
    ),
    "health_fixtures": len(health),
    "health_state_correct": sum(
        yes(r["state_correct"]) for r in health
    ),
    "health_reason_correct": sum(
        yes(r["reason_correct"]) for r in health
    ),
    "paired_comparisons": paired,
    "minutes": (time.perf_counter() - START) / 60,
    "limitations": [
        "Bootstrap intervals are exploratory and conditional on tested policies.",
        "Scenario records are not independent individual observations.",
        "Replay checks compare reconstructed inputs, not historical observation hashes.",
        "Transfer assignment observation does not establish causal completion.",
        "Native simulator preflight is not an independent ground truth.",
        "Controlled health fixtures do not establish empirical diagnostic calibration.",
        "Operational baselines are simplified reference methods.",
        "No human usefulness evaluation was performed.",
    ],
}

dump("completion.json", report)

print("\nFINAL ACCURACY TABLE")
for r in summary:
    print(
        r["kind"], r["method"],
        "accuracy=", round(100 * r["accuracy"], 4),
        "coverage=", round(100 * r["coverage"], 4),
        "wrong=", r["incorrect"],
        "unknown=", r["unknown"]
    )

print("\nFINAL AUDIT COMPLETED")
print(json.dumps(report, indent=2))
print("OUTPUT:", OUT.resolve())
