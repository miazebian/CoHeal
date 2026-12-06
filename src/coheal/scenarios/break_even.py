"""Break-even analysis (paper Eqs. 46-48): when is an extra always-active agent
worth its standing cost compared with a dormant Recovery Seed?

Inputs and their status:
  * Delta L_F (mission loss saved per failure event of category F by the extra
    agent over the Seed): SYNTHETIC simulator result, from the Step 0
    ``seed-value`` run (paired, system-level 95% CI).
  * Delta C (extra CPU-seconds per mission hour of the agent over the Seed):
    MEASURED on a laptop, from the ``cost-profile`` run, at a given decision rate.
  * Failure frequency p (events per mission hour) and the value lambda of one
    CPU-second expressed in weighted outage-seconds: ASSUMED. They are never
    estimated here; results are reported over explicit grids.

Net benefit of the extra agent per mission hour (Eq. 47):
    NB = p * Delta L_F - lambda * Delta C
Break-even frequency (Eq. 48):
    p* = lambda * Delta C / Delta L_F
The extra agent pays off only when failures happen more often than p*.
Memory is a fixed reservation (MB held for the whole mission) and is reported
separately; it is not converted into outage-seconds.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

CATEGORIES = {"plane_loss": "both recovery agents lost",
              "gray_pure": "one agent silently disabled (gray)",
              "host_crash": "one agent's host crashes",
              "stochastic": "random correlated failures"}
RATES_HZ = (1.0, 5.0, 10.0)
FAILURE_FREQUENCIES = (0.01, 0.1, 1.0, 10.0)          # events per mission hour (ASSUMED)
LAMBDAS = (0.001, 0.01, 0.1, 1.0)                     # outage-s per CPU-s (ASSUMED)
MIXES = {  # ASSUMED shares among failure events; not measured frequencies
    "mostly_mild": {"plane_loss": .05, "gray_pure": .25, "host_crash": .25, "stochastic": .45},
    "severe": {"plane_loss": .30, "gray_pure": .30, "host_crash": .20, "stochastic": .20},
    "all_agents_lost_only": {"plane_loss": 1.0},
}


@dataclass(frozen=True)
class BreakEvenInputs:
    seed_value: Path
    cost_profile: Path


def _load(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def run_break_even(inputs: BreakEvenInputs) -> dict:
    seed_summary, seed_hash = _load(inputs.seed_value / "summary.json")
    cost, cost_hash = _load(inputs.cost_profile / "summary.json")
    comparisons = seed_summary["summary"]["comparisons"]
    loss_saved = {}
    for category in CATEGORIES:
        result = comparisons[f"{category}|pooled"]["COHEAL_SEED-minus-MAR_OPTIMIZED|mission_loss"]
        # Seed minus agent: positive = the extra agent loses less mission.
        loss_saved[category] = {"mean": result["mean_difference"], "ci95": result["ci95"],
                                "n_systems": result["n_systems"],
                                "system_wins_ties_losses_for_seed": result["system_wins_ties_losses"]}
    active = cost["cpu"]["active_seconds_per_decision"]
    seed = cost["cpu"]["seed_seconds_per_tick"]
    def extra_cpu_per_hour(rate, which="mean"):
        if which == "mean":
            return (active["mean"] - seed["mean"]) * rate * 3600
        low = which == "low"  # smallest plausible gap: low active, high seed
        return ((active["ci95"][0] if low else active["ci95"][1])
                - (seed["ci95"][1] if low else seed["ci95"][0])) * rate * 3600
    cpu = {str(rate): {"mean": extra_cpu_per_hour(rate), "ci95": [extra_cpu_per_hour(rate, "low"),
                                                                   extra_cpu_per_hour(rate, "high")]}
           for rate in RATES_HZ}
    def p_star(lam, delta_c, delta_l):
        return None if delta_l <= 0 else lam * delta_c / delta_l
    per_category = {}
    for category, saved in loss_saved.items():
        rows = {}
        for rate in RATES_HZ:
            delta_c = cpu[str(rate)]["mean"]
            rows[str(rate)] = {
                "cpu_seconds_per_saved_outage_second": {
                    str(p): (delta_c / (p * saved["mean"]) if saved["mean"] > 0 else None)
                    for p in FAILURE_FREQUENCIES},
                "break_even_events_per_hour": {
                    str(lam): {"mean": p_star(lam, delta_c, saved["mean"]),
                               # conservative range: large saving & small cost vs the reverse
                               "range": [p_star(lam, cpu[str(rate)]["ci95"][0], saved["ci95"][1]),
                                         p_star(lam, cpu[str(rate)]["ci95"][1], saved["ci95"][0])]}
                    for lam in LAMBDAS}}
        per_category[category] = rows
    mixes = {}
    for name, shares in MIXES.items():
        delta_l = sum(share * loss_saved[category]["mean"] for category, share in shares.items())
        mixes[name] = {"shares": shares, "expected_loss_saved_per_event": delta_l,
                       "break_even_events_per_hour": {str(rate): {str(lam): p_star(lam, cpu[str(rate)]["mean"], delta_l)
                                                                  for lam in LAMBDAS} for rate in RATES_HZ}}
    return {"label": "Break-even: extra active agent vs dormant Seed (Eqs. 46-48)",
            "inputs": {"seed_value": str(inputs.seed_value), "seed_value_summary_sha256": seed_hash,
                       "cost_profile": str(inputs.cost_profile), "cost_profile_summary_sha256": cost_hash},
            "status": {"loss_saved": "SYNTHETIC simulator result (weighted outage-seconds over a 10 s post-fault horizon)",
                       "extra_cpu": "MEASURED laptop CPU, Python implementation",
                       "failure_frequency_and_lambda": "ASSUMED grids, not estimates",
                       "mixes": "ASSUMED failure-category shares"},
            "loss_saved_per_event": loss_saved, "extra_cpu_seconds_per_hour": cpu,
            "extra_memory_bytes_reserved": cost["memory"]["active_above_bare_bytes"] - cost["memory"]["seed_above_bare_bytes"],
            "seed_activation_seconds": cost["activation"]["total_seconds"]["mean"],
            "per_category": per_category, "mixes": mixes,
            "grids": {"rates_hz": RATES_HZ, "failure_events_per_hour": FAILURE_FREQUENCIES,
                      "lambda_outage_seconds_per_cpu_second": LAMBDAS}}


def _num(value) -> str:
    if value is None:
        return "never"
    return f"{value:.3g}"


def render_report(report: dict) -> str:
    rate = "10.0"
    lines = [f"# {report['label']}", "",
             "- Loss saved per event: **synthetic** simulator result (Step 0).",
             "- Extra CPU of the agent: **measured** on a laptop.",
             "- Failure frequency and the value of a CPU-second (λ): **assumed** grids, never estimated.", "",
             "## Inputs", "",
             "| failure category | loss saved per event by extra agent (outage-s) | 95% CI | systems |",
             "|---|---|---|---|"]
    for category, value in report["loss_saved_per_event"].items():
        lines.append(f"| {CATEGORIES[category]} | {value['mean']:.3f} | "
                     f"[{value['ci95'][0]:.3f}, {value['ci95'][1]:.3f}] | {value['n_systems']} |")
    lines += ["", "| decisions/s | extra CPU-seconds per mission hour (agent − Seed) | 95% range |", "|---|---|---|"]
    for key, value in report["extra_cpu_seconds_per_hour"].items():
        lines.append(f"| {float(key):g} | {value['mean']:.3f} | [{value['ci95'][0]:.3f}, {value['ci95'][1]:.3f}] |")
    lines += ["", f"Extra memory reserved for the whole mission: {report['extra_memory_bytes_reserved'] / 1_048_576:.1f} MB "
              f"(not converted). Seed activation delay: {report['seed_activation_seconds']:.2f} s.", "",
              f"## Price of the extra agent at {float(rate):g} decisions/s", "",
              "CPU-seconds the extra agent spends for each weighted outage-second it saves, by assumed failure frequency:", "",
              "| failure category | " + " | ".join(f"{p:g} events/h" for p in report["grids"]["failure_events_per_hour"]) + " |",
              "|---|" + "---|" * len(report["grids"]["failure_events_per_hour"])]
    for category, rows in report["per_category"].items():
        lines.append(f"| {CATEGORIES[category]} | " + " | ".join(
            _num(rows[rate]["cpu_seconds_per_saved_outage_second"][str(p)])
            for p in report["grids"]["failure_events_per_hour"]) + " |")
    lines += ["", "## Break-even failure frequency p* (events per mission hour)", "",
              "The extra agent is worth it only if failures happen **more often** than p*. "
              "λ = how many weighted outage-seconds one CPU-second is worth to you (assumed).", "",
              "| failure category | " + " | ".join(f"λ={lam:g}" for lam in report["grids"]["lambda_outage_seconds_per_cpu_second"]) + " |",
              "|---|" + "---|" * len(report["grids"]["lambda_outage_seconds_per_cpu_second"])]
    for category, rows in report["per_category"].items():
        cells = []
        for lam in report["grids"]["lambda_outage_seconds_per_cpu_second"]:
            value = rows[rate]["break_even_events_per_hour"][str(lam)]
            low, high = value["range"]
            cells.append(f"{_num(value['mean'])} [{_num(low)}–{_num(high)}]")
        lines.append(f"| {CATEGORIES[category]} | " + " | ".join(cells) + " |")
    lines += ["", "## Assumed failure mixes", "",
              "| mix | expected loss saved per event | " + " | ".join(
                  f"p* at λ={lam:g}" for lam in report["grids"]["lambda_outage_seconds_per_cpu_second"]) + " |",
              "|---|---|" + "---|" * len(report["grids"]["lambda_outage_seconds_per_cpu_second"])]
    for name, mix in report["mixes"].items():
        lines.append(f"| {name} {mix['shares']} | {mix['expected_loss_saved_per_event']:.3f} | " + " | ".join(
            _num(mix["break_even_events_per_hour"][rate][str(lam)])
            for lam in report["grids"]["lambda_outage_seconds_per_cpu_second"]) + " |")
    lines += ["", "## Reading this", "",
              "- Laptop CPU is cheap in absolute terms, so for small λ the extra agent breaks even at low failure rates. "
              "The decision therefore hinges on how scarce compute and memory are on the real platform, which is not measured here.",
              "- Memory is the larger measured difference and is a hard capacity limit, not a per-hour cost.",
              "- Loss saved comes from a 10 s synthetic horizon; it is mainly the Seed's activation delay times the service weight."]
    return "\n".join(lines) + "\n"


def save_break_even(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")
