from pathlib import Path
from collections import defaultdict
from random import Random
from time import perf_counter
import csv
import json
import numpy as np
import torch

from coheal.scenarios import explainability as ex

ROOT = Path("artifacts/step3b-stabilisation")
OUT = Path("artifacts/explainability-comparative-v1")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (7, 19, 31, 43, 59, 71, 83, 97)
COUNT = 48
N_DECISIONS = 300
PERMUTATIONS = 200
LIME_SAMPLES = 512
IG_STEPS = 64
BOOTSTRAPS = 2000
K_VALUES = (1, 3, 5)
METHODS = (
    "SHAP",
    "LIME",
    "Integrated_Gradients",
    "Saliency",
    "Occlusion",
    "Random",
)

torch.set_num_threads(1)
torch.manual_seed(20261215)
np.random.seed(20261215)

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

def save_json(name, data):
    (OUT / name).write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

def preference_grad(net, rows, cand):
    rows = rows.detach().clone().requires_grad_(True)
    n = rows.shape[0]

    values, _ = net(
        rows,
        torch.full((n,), cand["previous"], dtype=torch.long),
        torch.full((n,), cand["role"], dtype=torch.long),
        cand["memory"].expand(n, -1).contiguous()
    )

    score = (
        values[:, cand["chosen"]]
        - values[:, cand["alternative"]]
    )

    return torch.autograd.grad(
        score.sum(), rows
    )[0].detach()

def attribution(method, net, cand, base, seed):
    x = torch.tensor(
        cand["observation"], dtype=torch.float32
    )
    n = x.numel()
    delta = x - base

    gen = torch.Generator().manual_seed(seed)

    if method == "SHAP":
        return ex.shapley(
            net, cand, base, PERMUTATIONS, seed
        )

    if method == "Integrated_Gradients":
        alpha = (
            torch.arange(IG_STEPS, dtype=x.dtype) + 0.5
        ) / IG_STEPS

        points = (
            base.unsqueeze(0)
            + alpha.unsqueeze(1) * delta.unsqueeze(0)
        )

        gradients = preference_grad(net, points, cand)
        return delta * gradients.mean(dim=0)

    if method == "Saliency":
        return preference_grad(
            net, x.unsqueeze(0), cand
        )[0]

    if method == "Occlusion":
        rows = x.repeat(n, 1)
        idx = torch.arange(n)
        rows[idx, idx] = base[idx]

        full = ex.preference(
            net, x.unsqueeze(0), cand
        )[0]

        return full - ex.preference(net, rows, cand)

    if method == "LIME":
        # LIME-style local weighted linear surrogate
        # over binary feature-presence perturbations.
        masks = torch.randint(
            0, 2, (LIME_SAMPLES, n), generator=gen
        ).float()

        masks[0] = 1
        masks[1] = 0

        rows = base + masks * delta
        targets = ex.preference(net, rows, cand)

        distance = torch.sqrt(
            ((1 - masks) ** 2).mean(dim=1)
        )

        weights = torch.exp(
            -(distance ** 2) / (0.25 ** 2)
        )

        design = torch.cat([
            torch.ones((LIME_SAMPLES, 1)),
            masks
        ], dim=1).double()

        w = weights.double()
        y = targets.double()

        reg = torch.eye(n + 1, dtype=torch.float64) * 0.01
        reg[0, 0] = 0

        coefficients = torch.linalg.solve(
            design.T @ (w[:, None] * design) + reg,
            design.T @ (w * y)
        )

        return coefficients[1:].float()

    if method == "Random":
        return torch.rand(n, generator=gen)

    raise ValueError(method)

def faithfulness(net, cand, phi, base):
    x = torch.tensor(
        cand["observation"], dtype=torch.float32
    )

    full = float(ex.preference(
        net, x.unsqueeze(0), cand
    )[0])

    # Positive attribution supports the selected action.
    order = torch.argsort(phi, descending=True)
    results = {}

    for k in K_VALUES:
        indices = order[:k]
        deleted = x.clone()
        deleted[indices] = base[indices]

        inserted = base.clone()
        inserted[indices] = x[indices]

        results[f"deletion_k{k}"] = full - float(
            ex.preference(
                net, deleted.unsqueeze(0), cand
            )[0]
        )

        results[f"insertion_k{k}"] = float(
            ex.preference(
                net, inserted.unsqueeze(0), cand
            )[0]
        ) - float(
            ex.preference(
                net, base.unsqueeze(0), cand
            )[0]
        )

    return results

def sparsity(phi):
    mass = phi.abs()
    total = float(mass.sum())

    if total < 1e-12:
        return 0

    ordered = torch.sort(
        mass, descending=True
    ).values

    cumulative = torch.cumsum(ordered, dim=0)

    return int(
        (cumulative < 0.90 * total).sum()
    ) + 1

def mean_ci(values, groups, seed=42):
    # Hierarchical bootstrap:
    # resample training seeds, then decisions.
    rng = np.random.default_rng(seed)
    grouped = defaultdict(list)

    for value, group in zip(values, groups):
        grouped[group].append(float(value))

    keys = list(grouped)
    arrays = {
        k: np.asarray(v, dtype=float)
        for k, v in grouped.items()
    }

    estimates = []

    for _ in range(BOOTSTRAPS):
        selected = rng.choice(
            keys, size=len(keys), replace=True
        )

        pooled = [
            rng.choice(
                arrays[k],
                size=len(arrays[k]),
                replace=True
            )
            for k in selected
        ]

        estimates.append(
            float(np.concatenate(pooled).mean())
        )

    return (
        float(np.mean(values)),
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5))
    )

print("=" * 80)
print("COHEAL COMPARATIVE EXPLAINABILITY")
print("Frozen checkpoints - no training")
print("Output:", OUT.resolve())
print("=" * 80)

networks = {}
reference = defaultdict(list)
candidates = []
trace_records = []
fields = {}

# Reproduce the original reserved-case collection.
for parent in ("c1", "d"):
    _, cases = ex.reserved_cases(parent, COUNT)

    for seed in SEEDS:
        print(
            f"Collecting {parent}, seed {seed}",
            flush=True
        )

        net, opts, spec, splits = ex.load_policy(
            ROOT, parent, seed
        )

        networks[(parent, seed)] = net

        reference[parent].extend(
            ex._reference_observations(
                net, opts, splits["validation"],
                spec.evaluation_seed
            )
        )

        for case in cases:
            env = case.environment(**opts)
            fields[parent] = list(env.observation_fields)

            traces, cands, outcome = ex.traced_episode(
                env, net, spec.evaluation_seed,
                record_decisions=True
            )

            for trace in traces:
                trace_records.append({
                    "suite": parent,
                    "seed": seed,
                    "case": case.name,
                    **trace
                })

            candidates.extend([
                {
                    **c,
                    "suite": parent,
                    "seed": seed,
                    "case": case.name
                }
                for c in cands
            ])

baseline = {
    parent: torch.tensor(
        np.asarray(rows).mean(axis=0),
        dtype=torch.float32
    )
    for parent, rows in reference.items()
}

picked = Random(ex.RESERVED_SEED).sample(
    candidates,
    min(N_DECISIONS, len(candidates))
)

assert len(picked) == N_DECISIONS

print("Dependency traces:", len(trace_records))
print("Eligible attribution decisions:", len(candidates))
print("Selected attribution decisions:", len(picked))

save_json("protocol.json", {
    "training_seeds": list(SEEDS),
    "reserved_seed": ex.RESERVED_SEED,
    "suites": ["c1", "d"],
    "cases_per_suite": COUNT,
    "attribution_decisions": len(picked),
    "methods": list(METHODS),
    "shap_permutations": PERMUTATIONS,
    "lime_samples": LIME_SAMPLES,
    "integrated_gradients_steps": IG_STEPS,
    "bootstrap_replicates": BOOTSTRAPS,
    "training": False,
    "target": "Q(chosen) - Q(best feasible alternative)",
    "reference": "Mean development-validation observation",
    "memory_and_previous_action": "Held fixed",
    "robustness": "One baseline-replacement perturbation",
    "limitations": [
        "Synthetic simulator",
        "LIME-style weighted linear surrogate",
        "Perturbed observations need not be physically reachable",
        "Explanation ablation measures information availability",
        "No human interpretability study"
    ]
})

# Evaluate all attribution methods on identical decisions.
rows = []
explanations = []
selected_traces = []

trace_index = {
    (t["suite"], t["seed"], t["case"],
     t["step"], t["role"]): t
    for t in trace_records
}

attr_start = perf_counter()

for i, cand in enumerate(picked):
    parent = cand["suite"]
    seed = cand["seed"]
    net = networks[(parent, seed)]
    base = baseline[parent]

    x = torch.tensor(
        cand["observation"], dtype=torch.float32
    )

    role = ex.ROLES[cand["role"]]

    trace = trace_index[(
        parent, seed, cand["case"],
        cand["step"], role
    )]

    selected_traces.append(trace)

    random_seed = ex.RESERVED_SEED + i

    # Same perturbation for every method.
    perturbed = dict(cand)
    changed = x.clone()

    active = torch.where(
        (x - base).abs() > 1e-8
    )[0].tolist()

    rng = Random(random_seed)

    if active:
        feature = rng.choice(active)
        changed[feature] = base[feature]

    perturbed["observation"] = changed.tolist()

    for method in METHODS:
        t0 = perf_counter()

        phi = attribution(
            method, net, cand, base, random_seed
        )

        latency = (perf_counter() - t0) * 1000

        phi_repeat = attribution(
            method, net, cand, base,
            random_seed + 100000
        )

        phi_perturbed = attribution(
            method, net, perturbed, base,
            random_seed
        )

        assert torch.isfinite(phi).all(), method

        row = {
            "decision_id": i,
            "suite": parent,
            "seed": seed,
            "case": cand["case"],
            "step": cand["step"],
            "role": role,
            "method": method,
            "latency_ms": latency,
            "stability_spearman": ex.spearman(
                phi.tolist(), phi_repeat.tolist()
            ),
            "perturbation_spearman": ex.spearman(
                phi.tolist(), phi_perturbed.tolist()
            ),
            "features_for_90pct_mass": sparsity(phi),
            "perturbation_changed_input": bool(active),
            **faithfulness(net, cand, phi, base)
        }

        rows.append(row)

        order = torch.argsort(
            phi.abs(), descending=True
        )[:5]

        explanations.append({
            "decision_id": i,
            "method": method,
            "top_features": [
                {
                    "feature": fields[parent][j],
                    "attribution": float(phi[j])
                }
                for j in order.tolist()
            ]
        })

    if (i + 1) % 10 == 0:
        elapsed = perf_counter() - attr_start
        eta = elapsed / (i + 1) * (
            len(picked) - i - 1
        )

        print(
            f"Attribution {i+1}/{len(picked)} "
            f"| elapsed {elapsed/60:.1f} min "
            f"| ETA {eta/60:.1f} min",
            flush=True
        )

        save_csv("attribution_raw.csv", rows)

save_csv("attribution_raw.csv", rows)
save_json("attribution_examples.json", explanations)

# Summaries and paired confidence intervals.
metrics = [
    "deletion_k1",
    "deletion_k3",
    "deletion_k5",
    "insertion_k1",
    "insertion_k3",
    "insertion_k5",
    "stability_spearman",
    "perturbation_spearman",
    "features_for_90pct_mass",
    "latency_ms"
]

summary = []
paired = []

for method in METHODS:
    subset = [
        r for r in rows if r["method"] == method
    ]

    for metric in metrics:
        eligible = [
            r for r in subset
            if metric != "perturbation_spearman"
            or r["perturbation_changed_input"]
        ]

        values = [r[metric] for r in eligible]
        groups = [r["seed"] for r in eligible]

        if not values:
            continue

        avg, lo, hi = mean_ci(values, groups)

        summary.append({
            "method": method,
            "metric": metric,
            "decisions": len(values),
            "mean": avg,
            "median": float(np.median(values)),
            "ci95_lower": lo,
            "ci95_upper": hi
        })

lookup = {
    (r["decision_id"], r["method"]): r
    for r in rows
}

for method in METHODS:
    if method == "SHAP":
        continue

    for metric in metrics:
        differences = []
        groups = []

        for i in range(len(picked)):
            a = lookup[(i, "SHAP")]
            b = lookup[(i, method)]

            if (
                metric == "perturbation_spearman"
                and not a["perturbation_changed_input"]
            ):
                continue

            differences.append(
                a[metric] - b[metric]
            )
            groups.append(a["seed"])

        if not differences:
            continue

        avg, lo, hi = mean_ci(differences, groups)

        paired.append({
            "proposed": "SHAP",
            "baseline": method,
            "metric": metric,
            "shap_minus_baseline": avg,
            "ci95_lower": lo,
            "ci95_upper": hi,
            "ci_excludes_zero": lo > 0 or hi < 0
        })

save_csv("attribution_summary.csv", summary)
save_csv("paired_comparisons.csv", paired)

# Explanation information-coverage ablation.
# Same underlying decisions; no policy modifications.
ablation = []

for mode in (
    "SHAP_only",
    "Dependency_only",
    "Full_CoHeal"
):
    has_dependency = mode != "SHAP_only"
    has_attribution = mode != "Dependency_only"

    correct = wrong = unknown = 0
    blocker_cases = 0
    blocker_covered = 0

    for trace in selected_traces:
        blockers = [
            a for a in trace["actions"]
            if not a["available"] and a["reason"]
        ]

        blocker_cases += bool(blockers)

        if has_dependency:
            blocker_covered += bool(blockers)

            for claim in trace["claims"]:
                verdict = claim["verdict"]

                correct += verdict == "correct"
                wrong += verdict == "wrong"
                unknown += verdict == "unverifiable"

    checked = correct + wrong
    total = checked + unknown

    ablation.append({
        "method": mode,
        "decisions": len(selected_traces),
        "dependency_claims_correct": correct,
        "dependency_claims_wrong": wrong,
        "dependency_claims_unknown": unknown,
        "dependency_claim_accuracy": (
            correct / checked if checked else None
        ),
        "dependency_evidence_coverage": (
            checked / total if total else None
        ),
        "decisions_with_reported_blockers": blocker_cases,
        "decisions_with_blocker_explanation": blocker_covered,
        "blocker_information_coverage": (
            blocker_covered / blocker_cases
            if blocker_cases else None
        ),
        "provides_policy_attribution": has_attribution,
        "provides_dependency_explanation": has_dependency,
        "information_types_provided": (
            int(has_dependency) + int(has_attribution)
        )
    })

save_csv("explanation_ablation.csv", ablation)

# Full dependency-trace correctness summary.
claim_counts = defaultdict(int)
claim_kinds = defaultdict(lambda: defaultdict(int))

for trace in trace_records:
    for claim in trace["claims"]:
        verdict = claim["verdict"]
        claim_counts[verdict] += 1
        claim_kinds[claim["kind"]][verdict] += 1

save_json("dependency_validation.json", {
    "decisions": len(trace_records),
    "claims": dict(claim_counts),
    "claims_by_kind": {
        k: dict(v) for k, v in claim_kinds.items()
    }
})

# Figures.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

for metric in metrics:
    selected = [
        r for r in summary if r["metric"] == metric
    ]

    if not selected:
        continue

    names = [r["method"] for r in selected]
    values = [r["mean"] for r in selected]

    errors = [
        [
            max(0, r["mean"] - r["ci95_lower"])
            for r in selected
        ],
        [
            max(0, r["ci95_upper"] - r["mean"])
            for r in selected
        ]
    ]

    plt.figure(figsize=(9, 5))
    plt.bar(names, values, yerr=errors, capsize=4)
    plt.ylabel(metric.replace("_", " "))
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        FIG / f"{metric}.png", dpi=300
    )
    plt.close()

plt.figure(figsize=(7, 4))
plt.bar(
    [r["method"] for r in ablation],
    [r["information_types_provided"] for r in ablation]
)
plt.ylabel("Information types provided")
plt.yticks([0, 1, 2])
plt.tight_layout()
plt.savefig(
    FIG / "explanation_information_coverage.png",
    dpi=300
)
plt.close()

# Final report.
lines = [
    "# CoHeal comparative explainability",
    "",
    "Frozen policies; no additional training.",
    "",
    "## Attribution comparison",
    "",
    "| Method | Deletion k=5 | Stability | Robustness | Latency ms |",
    "|---|---:|---:|---:|---:|"
]

means = {
    (r["method"], r["metric"]): r["mean"]
    for r in summary
}

for method in METHODS:
    lines.append(
        f"| {method} | "
        f"{means[(method, 'deletion_k5')]:.6f} | "
        f"{means[(method, 'stability_spearman')]:.4f} | "
        f"{means.get((method, 'perturbation_spearman'), 0):.4f} | "
        f"{means[(method, 'latency_ms')]:.3f} |"
    )

lines.extend([
    "",
    "## Interpretation limitations",
    "",
    "- Confidence intervals are exploratory and pointwise.",
    "- Attribution explains the local utility preference.",
    "- LIME uses a weighted local linear surrogate.",
    "- Perturbations may be outside physically reachable states.",
    "- Information coverage is not independent semantic completeness.",
    "- No human interpretability claim is established.",
    "- No causal superiority of combined explanations is assumed."
])

(OUT / "report.md").write_text(
    "\n".join(lines), encoding="utf-8"
)

assert len(rows) == N_DECISIONS * len(METHODS)

completion = {
    "status": "complete",
    "training_seeds": len(SEEDS),
    "dependency_traces": len(trace_records),
    "attribution_decisions": len(picked),
    "attribution_methods": len(METHODS),
    "attribution_evaluations": len(rows),
    "execution_minutes": (perf_counter() - START) / 60,
    "training_performed": False
}

save_json("completion.json", completion)

print("\n" + "=" * 80)
print("COMPARATIVE EXPLAINABILITY COMPLETED")
print(json.dumps(completion, indent=2))

print("\nATTRIBUTION RESULTS")
for method in METHODS:
    print(
        f"{method:24s} "
        f"deletion_k5={means[(method, 'deletion_k5')]:.6f} "
        f"stability={means[(method, 'stability_spearman')]:.4f} "
        f"latency={means[(method, 'latency_ms')]:.2f} ms"
    )

print("\nEXPLANATION ABLATION")
for row in ablation:
    print(json.dumps(row))

print("\nResults:", OUT.resolve())
print("=" * 80)
