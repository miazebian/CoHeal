"""Explainability experiment (PLAN-AIH-XAI.md section 2; paper Section III-J).

E1  Dependency decision traces. For every decision of the frozen COHEAL_QMIX policy, each role's `operational`
    status (with the own prerequisites that are unmet in its delivered view), every action's mask status with the
    unsatisfied condition, the chosen action and the Q-values. Every claimed reason is checked automatically
    against the simulator's ground truth at that step: correct / unverifiable (the evidence was not delivered:
    reported as unknown, never as failure) / wrong.
E2  Permutation-Shapley attribution of the action-preference score g = Q(a*) - Q(a_alt) (Eq. 40) over the current
    observation fields, the GRU memory and previous action held fixed (attribution of the local utility, not the
    mixer; Eq. 41 additivity holds by construction and is checked). Faithfulness by a deletion test, stability by
    rank correlation across permutation seeds, overhead MEASURED as wall time.
Requires the environment without a telemetry bus (local_view), as in every Step 3b suite. SYNTHETIC results.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter

import torch

from coheal.core.dependencies import Relationship, _feasible
from coheal.learning.environment import ACTIONS, ROLES
from coheal.learning.observation import UNKNOWN, bind, local_view
from coheal.learning.qmix_networks import LocalController
from coheal.scenarios import stabilisation as st
from coheal.scenarios.ai_health import RESERVED_SEED, SEEDS, _reference_observations, load_policy, reserved_cases
from coheal.simulation.actions import AssignRelay, ReassignTask, apply_action

SHAP_DECISIONS = 300
PERMUTATIONS = 200
DELETION_K = (1, 3, 5)
RANDOM_DRAWS = 20


# ---------------------------------------------------------------- E1: traces
def _functions(role, network) -> dict:
    """{function name: satisfied?} for the role's own prerequisites in ``network`` (host liveness included)."""
    alternatives = {}
    for edge in role.relationships:
        if edge.relationship is Relationship.DEPENDS_ON:
            alternatives.setdefault(edge.function, []).append(edge.target)
    out = {"host": network.is_operational(role.host) and role.enabled}
    out.update({name: any(_feasible(t, role.host, network) for t in targets) for name, targets in alternatives.items()})
    return out


def _delivered(role, function: str, truth, reporters) -> bool:
    """Was all evidence for this own prerequisite delivered (target UAV, or the resource's host, is a reporter)?"""
    for edge in role.relationships:
        if edge.relationship is Relationship.DEPENDS_ON and edge.function == function:
            target = edge.target.identifier
            resource = truth.network.resources.get(target)
            if (resource.host if resource is not None else target) not in reporters:
                return False
    return True


def trace_step(env, role: str) -> dict:
    """The explanation of one role's mask at the current step, plus its ground-truth check."""
    if env.telemetry is not None:
        raise ValueError("Traces require the local_view environment (no telemetry bus)")
    truth = env.get_global_state(include_history=False)["snapshot"]
    view = local_view(truth, role)
    instance = truth.instances[role]
    authorized = truth.command_owners.get(role) == instance.instance_id
    busy = any(("role", role) in work.locks for work in env.get_global_state(include_history=False)["pending"])
    seen = _functions(view.projected.instances[role].role, view.projected.network)
    real = _functions(instance.role, truth.network)
    claims = []

    def claim(kind, text, verdict):
        claims.append({"kind": kind, "claim": text, "verdict": verdict})

    unmet = [name for name, ok in seen.items() if not ok]
    if view.operational != 1:
        for name in unmet:
            if not real[name]:
                verdict = "correct"
            elif name == "host" or _delivered(instance.role, name, truth, view.reporters):
                verdict = "wrong"            # the evidence was delivered, yet the prerequisite holds in truth
            else:
                verdict = "unverifiable"     # reported unknown because the evidence was not delivered
            claim("own_prerequisite", f"{role} not operational: own prerequisite '{name}' unmet in delivered view",
                  verdict)
    masks = env.get_available_actions()[role]
    actions = []
    for index, command in enumerate(env._catalog[role], start=1):
        reason = None
        if masks[index]:
            ok = apply_action(truth, bind(command, truth, role)).success
            if not ok and not busy and authorized:
                # allowed by the local mask but fails in truth: unverifiable if something was not delivered
                verdict = "unverifiable" if set(view.reporters) != {n for n in truth.network.nodes
                                                                     if truth.network.is_operational(n)} else "wrong"
                claim("feasible", f"{ACTIONS[index]} feasible", verdict)
            else:
                claim("feasible", f"{ACTIONS[index]} feasible", "correct")
        elif not authorized:
            reason = "no command authority"
            claim("authority", f"{ACTIONS[index]} masked: {reason}", "correct" if truth.command_owners.get(role)
                  != instance.instance_id else "wrong")
        elif busy:
            reason = "role busy with a pending command"
            claim("busy", f"{ACTIONS[index]} masked: {reason}", "correct")
        elif view.operational != 1:
            reason = "acting role not operational: " + ", ".join(unmet or ["status unknown"])
        elif isinstance(command, (AssignRelay, ReassignTask)) and view.task_status.get(command.task_id) is not False:
            known = command.task_id in view.task_status
            reason = "task already up" if known else "task status unknown (not delivered)"
            if known:
                claim("task_status", f"{ACTIONS[index]} masked: {reason}", "correct" if truth.service_up(command.task_id) else "wrong")
            else:
                claim("task_status", f"{ACTIONS[index]} masked: {reason}", "unverifiable")
        else:
            result = apply_action(view.projected, bind(command, view.projected, role))
            codes = sorted({b.code for b in result.event.blockers})
            reason = "infeasible: " + ", ".join(codes)
            real_ok = apply_action(truth, bind(command, truth, role)).success
            unknown = any(b.unknown for b in result.event.blockers)
            claim("infeasible", f"{ACTIONS[index]} masked: {reason}", "correct" if not real_ok else
                  "unverifiable" if unknown or set(view.reporters) != {n for n in truth.network.nodes
                                                                         if truth.network.is_operational(n)}
                  else "wrong")
        actions.append({"action": ACTIONS[index], "available": masks[index], "reason": reason})
    return {"role": role, "operational": view.operational, "unmet_prerequisites": unmet,
            "authorized": authorized, "busy": busy, "actions": actions, "claims": claims}


def traced_episode(env, network, seed: int, record_decisions: bool = False) -> tuple[list, list, dict]:
    """Play the intact policy greedily; return traces, SHAP candidates and the outcome."""
    observations, masks = env.reset(), env.get_available_actions()
    controllers = {role: LocalController(network, i, seed + i) for i, role in enumerate(ROLES)}
    previous, done, traces, candidates, step = {}, False, [], [], 0
    while not done:
        instances = {role: env.get_local_instance_id(role) for role in ROLES}
        for role in ROLES:
            if instances[role] != previous.get(role):
                controllers[role].restore_instance(instances[role])
        previous = instances
        joint = {}
        for index, role in enumerate(ROLES):
            started = perf_counter()
            trace = trace_step(env, role)
            memory, prior = controllers[role].memory.clone(), controllers[role].previous
            action = controllers[role].select(observations[role], masks[role])
            trace.update(step=step, chosen=ACTIONS[action], q_values=list(controllers[role].last_values),
                         seconds=perf_counter() - started)
            traces.append(trace)
            feasible = [a for a, ok in enumerate(masks[role]) if ok]
            if record_decisions and len(feasible) >= 2:
                q = controllers[role].last_values
                alt = max((a for a in feasible if a != action), key=lambda a: q[a])
                candidates.append({"observation": observations[role], "memory": memory, "previous": prior,
                                   "role": index, "chosen": action, "alternative": alt, "step": step})
            joint[role] = action
        observations, _, done, masks = env.step(joint)
        step += 1
    final = env.get_global_state()
    return traces, candidates, {"mission_loss": final["mission_loss"],
                                "recovery_success": final["trajectory"][-1]["mission_availability"] == 1}


# ---------------------------------------------------------------- E2: Shapley attribution of g (Eq. 40-41)
@torch.no_grad()
def preference(network, rows: torch.Tensor, candidate: dict) -> torch.Tensor:
    n = rows.shape[0]
    values, _ = network(rows, torch.full((n,), candidate["previous"], dtype=torch.long),
                        torch.full((n,), candidate["role"], dtype=torch.long),
                        candidate["memory"].expand(n, -1).contiguous())
    return values[:, candidate["chosen"]] - values[:, candidate["alternative"]]


def shapley(network, candidate: dict, baseline: torch.Tensor, permutations: int, seed: int) -> torch.Tensor:
    """Permutation-sampling Shapley values of g; phi.sum() == g(x) - g(baseline) exactly (telescoping)."""
    x = torch.tensor(candidate["observation"], dtype=baseline.dtype)
    n = x.numel()
    generator = torch.Generator().manual_seed(seed)
    phi = torch.zeros(n, dtype=baseline.dtype)
    steps = torch.arange(n + 1).unsqueeze(1)
    for _ in range(permutations):
        order = torch.randperm(n, generator=generator)
        rank = torch.empty(n, dtype=torch.long)
        rank[order] = torch.arange(n)
        mask = (rank.unsqueeze(0) < steps).to(baseline.dtype)          # row k: first k features of the order
        g = preference(network, baseline + mask * (x - baseline), candidate)
        phi[order] += g[1:] - g[:-1]
    return phi / permutations


def deletion(network, candidate: dict, phi: torch.Tensor, baseline: torch.Tensor, k: int, rng: Random) -> dict:
    x = torch.tensor(candidate["observation"], dtype=baseline.dtype)
    full = float(preference(network, x.unsqueeze(0), candidate)[0])

    def drop(indices):
        y = x.clone()
        y[list(indices)] = baseline[list(indices)]
        return full - float(preference(network, y.unsqueeze(0), candidate)[0])

    top = torch.argsort(phi, descending=True)[:k].tolist()
    randoms = [drop(rng.sample(range(x.numel()), k)) for _ in range(RANDOM_DRAWS)]
    return {"top": drop(top), "random": mean(randoms)}


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for m in range(i, j + 1):
                r[order[m]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** .5
    return num / den if den else 0.0


def _cluster_bootstrap(groups: dict, replicates: int, seed: int) -> list[float]:
    """Resample seeds, then values within each seed; mean of the pooled values."""
    rng = Random(seed)
    keys = list(groups)
    estimates = []
    for _ in range(replicates):
        pooled = []
        for key in (rng.choice(keys) for _ in keys):
            values = groups[key]
            pooled += [rng.choice(values) for _ in values]
        estimates.append(mean(pooled))
    estimates.sort()
    return [estimates[int(.025 * replicates)], estimates[int(.975 * replicates) - 1]]


# ---------------------------------------------------------------- experiment
def run(root: Path, seeds=SEEDS, count: int = 48, shap_decisions: int = SHAP_DECISIONS,
        permutations: int = PERMUTATIONS, replicates: int = 10000, progress=None) -> dict:
    out = {"traces": {}, "outcomes": {}, "shap": []}
    candidates, networks, baselines, fields = [], {}, {}, {}
    for parent in ("c1", "d"):
        _, cases = reserved_cases(parent, count)
        for seed in seeds:
            network, opts, spec, splits = load_policy(root, parent, seed)
            networks[(parent, seed)] = network
            # SHAP baseline: observations the intact policy sees on DEVELOPMENT validation cases
            baselines.setdefault(parent, []).extend(
                _reference_observations(network, opts, splits["validation"], spec.evaluation_seed))
            for case in cases:
                env = case.environment(**opts)
                fields[parent] = env.observation_fields
                traces, cands, outcome = traced_episode(env, network, spec.evaluation_seed, record_decisions=True)
                out["traces"][f"{parent}|{seed}|{case.name}"] = traces
                out["outcomes"][f"{parent}|{seed}|{case.name}"] = outcome
                candidates += [{**c, "suite": parent, "seed": seed, "case": case.name} for c in cands]
        if progress:
            progress(f"traces {parent} done")
    baseline = {p: torch.tensor([mean(col) for col in zip(*rows)]) for p, rows in baselines.items()}
    picked = Random(RESERVED_SEED).sample(candidates, min(shap_decisions, len(candidates)))
    rng = Random(RESERVED_SEED + 1)
    for number, cand in enumerate(picked):
        network, base = networks[(cand["suite"], cand["seed"])], baseline[cand["suite"]].to(torch.float32)
        started = perf_counter()
        phi = shapley(network, cand, base, permutations, RESERVED_SEED + number)
        seconds = perf_counter() - started
        phi2 = shapley(network, cand, base, permutations, RESERVED_SEED + 100000 + number)
        x = torch.tensor(cand["observation"], dtype=torch.float32)
        g_x = float(preference(network, x.unsqueeze(0), cand)[0])
        g_b = float(preference(network, base.unsqueeze(0), cand)[0])
        top = torch.argsort(phi.abs(), descending=True)[:5].tolist()
        out["shap"].append({"suite": cand["suite"], "seed": cand["seed"], "case": cand["case"], "step": cand["step"],
                            "role": ROLES[cand["role"]], "chosen": ACTIONS[cand["chosen"]],
                            "alternative": ACTIONS[cand["alternative"]], "g": g_x,
                            "additivity_error": abs(float(phi.sum()) - (g_x - g_b)),
                            "top_fields": [[fields[cand["suite"]][i], float(phi[i])] for i in top],
                            "deletion": {k: deletion(network, cand, phi, base, k, rng) for k in DELETION_K},
                            "stability_spearman": spearman(phi.tolist(), phi2.tolist()), "seconds": seconds})
    if progress:
        progress(f"SHAP: {len(out['shap'])} decisions explained")
    out["summary"] = summarize(out, replicates)
    out["summary"]["permutations"] = permutations
    return out


def summarize(out: dict, replicates: int = 10000) -> dict:
    verdicts = {"correct": 0, "unverifiable": 0, "wrong": 0}
    by_claim, wrong_examples, seconds, decisions = {}, [], [], 0
    for key, traces in out["traces"].items():
        for t in traces:
            decisions += 1
            seconds.append(t["seconds"])
            for c in t["claims"]:
                verdicts[c["verdict"]] += 1
                kind = c["kind"]
                by_claim.setdefault(kind, {"correct": 0, "unverifiable": 0, "wrong": 0})[c["verdict"]] += 1
                if c["verdict"] == "wrong" and len(wrong_examples) < 20:
                    wrong_examples.append({"episode": key, "step": t["step"], **c})
    checked = verdicts["correct"] + verdicts["wrong"]
    wrong_rate = verdicts["wrong"] / checked if checked else None
    summary = {"decisions_traced": decisions, "claims": verdicts, "claims_by_kind": by_claim,
               "wrong_rate_among_checkable": wrong_rate, "wrong_rate_ci95": _clopper(verdicts["wrong"], checked),
               "wrong_examples": wrong_examples,
               "trace_seconds": {"median": median(seconds), "max": max(seconds)}}
    shap = out["shap"]
    if shap:
        summary["shap"] = {"decisions": len(shap),
                           "max_additivity_error": max(s["additivity_error"] for s in shap),
                           "stability_spearman": {"median": median(s["stability_spearman"] for s in shap),
                                                  "mean": mean(s["stability_spearman"] for s in shap)},
                           "seconds": {"median": median(s["seconds"] for s in shap), "max": max(s["seconds"] for s in shap)},
                           "deletion": {}, "most_frequent_top_field": {}}
        for k in DELETION_K:
            groups = {}
            for s in shap:
                groups.setdefault(s["seed"], []).append(s["deletion"][k]["top"] - s["deletion"][k]["random"])
            pooled = [v for vs in groups.values() for v in vs]
            summary["shap"]["deletion"][k] = {"mean_top_minus_random": mean(pooled),
                                              "cluster_ci95": _cluster_bootstrap(groups, replicates, 17 + k),
                                              "mean_top": mean(s["deletion"][k]["top"] for s in shap),
                                              "mean_random": mean(s["deletion"][k]["random"] for s in shap)}
        counts = {}
        for s in shap:
            name = s["top_fields"][0][0]
            counts[name] = counts.get(name, 0) + 1
        summary["shap"]["most_frequent_top_field"] = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:10])
    return summary


def _clopper(k: int, n: int) -> list[float] | None:
    """Exact (Clopper-Pearson) 95% interval for k of n, by bisection on the binomial tail."""
    if not n:
        return None
    from math import comb

    def tail_ge(p):   # P(X >= k)
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))

    def tail_le(p):   # P(X <= k)
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))

    def solve(f, target, increasing):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(tail_ge, .025, True)
    upper = 1.0 if k == n else solve(tail_le, .025, False)
    return [lower, upper]


def render(summary: dict) -> str:
    c = summary["claims"]
    ci = summary["wrong_rate_ci95"]
    lines = ["# Explainability experiment (SYNTHETIC; reserved seed 20261215; frozen COHEAL_QMIX checkpoints)", "",
             "## E1: dependency decision traces, checked against simulator ground truth", "",
             f"- decisions traced: {summary['decisions_traced']}",
             f"- claims: correct {c['correct']}, unverifiable (evidence not delivered; reported as unknown) "
             f"{c['unverifiable']}, wrong {c['wrong']}",
             f"- wrong-claim rate among checkable claims: {summary['wrong_rate_among_checkable']:.4f} "
             f"(exact 95% CI [{ci[0]:.4f}, {ci[1]:.4f}])" if ci else "- no checkable claims",
             f"- trace time per decision (MEASURED, laptop): median {summary['trace_seconds']['median'] * 1000:.2f} ms, "
             f"max {summary['trace_seconds']['max'] * 1000:.2f} ms", "", "| claim kind | correct | unverifiable | wrong |",
             "|---|---|---|---|"]
    for kind, v in summary["claims_by_kind"].items():
        lines.append(f"| {kind} | {v['correct']} | {v['unverifiable']} | {v['wrong']} |")
    if summary["wrong_examples"]:
        lines += ["", "Wrong claims (first 20; each is investigated as a possible bug):", ""]
        lines += [f"- {w['episode']} step {w['step']}: {w['claim']}" for w in summary["wrong_examples"]]
    s = summary.get("shap")
    if s:
        lines += ["", "## E2: Shapley attribution of g = Q(a*) - Q(a_alt) (Eq. 40-41)", "",
                  f"- decisions explained: {s['decisions']} (only decisions with >= 2 feasible actions)",
                  f"- additivity (Eq. 41) max error: {s['max_additivity_error']:.2e}",
                  f"- stability (Spearman between two permutation seeds): median {s['stability_spearman']['median']:.3f}, "
                  f"mean {s['stability_spearman']['mean']:.3f}",
                  f"- time per explanation (MEASURED, laptop, {summary.get('permutations', PERMUTATIONS)} permutations): median "
                  f"{s['seconds']['median']:.3f} s, max {s['seconds']['max']:.3f} s", "",
                  "Faithfulness (deletion test): drop in g when the top-k attributed fields are set to the baseline, "
                  "minus the drop for k random fields (positive = the attribution identifies fields the policy uses).",
                  "", "| k | mean drop (top-k) | mean drop (random k) | top − random | cluster 95% CI (seeds, decisions) |",
                  "|---|---|---|---|---|"]
        for k, v in s["deletion"].items():
            lines.append(f"| {k} | {v['mean_top']:.4f} | {v['mean_random']:.4f} | {v['mean_top_minus_random']:+.4f} | "
                         f"[{v['cluster_ci95'][0]:+.4f}, {v['cluster_ci95'][1]:+.4f}] |")
        lines += ["", "Most frequent top-attributed field:", ""]
        lines += [f"- {name}: {n}" for name, n in s["most_frequent_top_field"].items()]
    lines += ["", "Notes: attributions describe the local utility network's numerical output, not the cause of a "
              "failure, and are relative to the documented baseline (mean development-validation observation).", ""]
    return "\n".join(lines)


def save(out: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(out["summary"], indent=2), encoding="utf-8")
    (output / "shap.json").write_text(json.dumps(out["shap"], indent=2), encoding="utf-8")
    sample = dict(list(out["traces"].items())[:10])
    (output / "trace_examples.json").write_text(json.dumps(sample, indent=2, default=str), encoding="utf-8")
    (output / "report.md").write_text(render(out["summary"]), encoding="utf-8")
