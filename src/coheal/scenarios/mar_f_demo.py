"""Controlled MAR-F architectural equivalence and footprint report."""

import json
from pathlib import Path

from coheal.scenarios.architecture_demo import _case, _cost, _setup, run_architecture_comparison
from coheal.scenarios.mar_resource_profile import profile_selected_controller


def run_mar_f(experiment: Path) -> dict:
    base, options, actions, services, design, held = _setup()
    by_name = {item.name: item for item in options}
    paired = []
    for fault in (*design, *held):
        results = {name: _case(base, (by_name[name],), fault, actions, services)
                   for name in ("S2", "C2", "R3", "S5", "C5", "R4")}
        paired.append({"fault": fault.scenario_id, "split": "design" if fault in design else "held_out",
                       "same_host": {name: {"mission_loss": result["mission_loss"],
                           "recovery_time": result["recovery_time"],
                           "restored": result["mission_restored"],
                           "recovered_tasks": result["recovered_tasks"],
                           "unresolved_tasks": result["unresolved_tasks"],
                           "bootstrap_time": result["bootstrap_time"],
                           "runtime": result["runtime"],
                           "selected_actions": result["selected_actions"]}
                           for name, result in results.items()}})
    parity = {host: all(
        all(row["same_host"][seed][field] == row["same_host"][cold][field]
            for field in ("mission_loss", "recovery_time", "restored", "bootstrap_time"))
        and row["same_host"][seed]["runtime"]["communication_bytes"] ==
            row["same_host"][cold]["runtime"]["communication_bytes"]
        and sum(row["same_host"][seed]["runtime"][key] for key in
                ("bootstrap_energy", "execution_energy", "failover_energy")) ==
            sum(row["same_host"][cold]["runtime"][key] for key in
                ("bootstrap_energy", "execution_energy", "failover_energy"))
        for row in paired)
              for host, seed, cold in (("D2", "S2", "C2"), ("D5", "S5", "C5"))}
    profile = profile_selected_controller(experiment)
    architecture = run_architecture_comparison()
    return {"label": "MAR-F controlled synthetic architecture validation",
            "design_faults": [fault.scenario_id for fault in design],
            "held_out_faults": [fault.scenario_id for fault in held],
            "same_host_cases": paired, "same_host_seed_cold_outcome_parity": parity,
            "same_host_costs": {name: _cost((by_name[name],))
                                for name in ("S2", "C2", "R3", "S5", "C5", "R4")},
            "resource_profile": profile, "architecture_comparison": architecture,
            "interpretation": {
                "seed_unique_capability_demonstrated": False,
                "cold_equivalence_scope": "same eligible host, one stored deterministic artifact, one role; equal activation phases and simulated permits",
                "mar_resource_gap": "legacy 0.2 one-core fraction is an assumption; measured inference fraction is reported by frequency and excludes monitoring, network, training and sensors",
                "limits": ["one small synthetic topology", "shared simulator action model",
                           "no real network or distributed authority", "no statistical inference",
                           "fixed 4096-byte deterministic artifact in architectural timeline",
                           "actual QMIX artifact profiled separately"]}}


def save_mar_f(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    lines = [report["label"],
             f"Seed/cold same-host parity: {report['same_host_seed_cold_outcome_parity']}",
             f"QMIX serialized bytes: {report['resource_profile']['serialized_policy_bytes']}",
             f"QMIX inference CPU seconds/call: {report['resource_profile']['inference_cpu_mean_seconds']:.7f}",
             "Fault | S2 | C2 | R3 | S5 | C5 | R4"]
    for row in report["same_host_cases"]:
        lines.append(row["fault"] + " | " + " | ".join(
            str(row["same_host"][name]["mission_loss"])
            for name in ("S2", "C2", "R3", "S5", "C5", "R4")))
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
