"""MEASURED laptop cost of an extra always-active recovery agent versus a dormant Seed.

What is measured (this machine, Python/PyTorch implementation of this repo):
  * CPU seconds and wall seconds per decision of an ACTIVE agent: build its
    local view from delivered reports, compute its action mask, and run the
    real trained QMIX local policy (Phase 09A capacity checkpoint).
  * CPU seconds per tick of a DORMANT Seed: receive/advance/observe one
    heartbeat on the message bus and check the timeout (send included, which
    charges the Seed conservatively).
  * Process memory (working set) of each, in separate fresh processes, plus a
    bare-Python process as the floor.
  * One-time Seed activation: import the ML runtime, decode the stored image,
    verify its SHA-256, load the network, first decision (cold process).
  * Storage: serialized policy bytes. Message size: pickled payload bytes of
    one telemetry report vs one heartbeat (Python object size, NOT on-air bytes).

What is NOT measured: battery or radio energy, an embedded CPU, an OS other
than this one, or a production (non-Python) runtime. CPU time is never
converted to energy. A Raspberry Pi run with a power meter is future work.

Only the standard library is imported at module level so the Seed and
bare-Python workers never load PyTorch.
"""

import argparse
import ctypes
import json
import os
import pickle
import platform
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter, process_time

DECISION_RATES = (1.0, 5.0, 10.0)
T_975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365,
         9: 2.306, 10: 2.262}


def _rss_bytes() -> int | None:
    """Current working set / resident set size in bytes."""
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = ctypes.c_void_p
        info = ctypes.windll.psapi.GetProcessMemoryInfo
        info.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
        return int(counters.WorkingSetSize) if info(process(), ctypes.byref(counters), counters.cb) else None
    try:
        with open("/proc/self/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return None


def _timed(step, seconds: float) -> dict:
    """Repeat ``step`` until at least ``seconds`` of wall time; long windows
    make the coarse Windows process-time clock (~15.6 ms ticks) negligible."""
    for _ in range(20):
        step()
    calls, cpu0, wall0 = 0, process_time(), perf_counter()
    while perf_counter() - wall0 < seconds:
        for _ in range(50):
            step()
        calls += 50
    cpu, wall = process_time() - cpu0, perf_counter() - wall0
    return {"calls": calls, "cpu_seconds_per_call": cpu / calls,
            "wall_seconds_per_call": wall / calls, "window_seconds": wall}


def _artifact(experiment: Path):
    from coheal.learning.policy_artifact import RecoveryPolicyArtifact
    run = experiment / "MATRA_INSPIRED_CAPACITY" / "seed-7"
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    chosen = next(row for row in history["history"] if row["episode"] == history["selected_episode"])
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    artifact = RecoveryPolicyArtifact.from_checkpoint(run / chosen["checkpoint"],
                                                        f"capacity-seed7-episode{chosen['episode']}")
    return artifact, config, str(run / chosen["checkpoint"])


def worker_bare(_args) -> dict:
    return {"rss_bytes": _rss_bytes()}


def worker_seed(args) -> dict:
    from coheal.simulation.messages import Message, MessageBus, MessageSettings
    bus = MessageBus(MessageSettings(delay=0, max_age=2))  # max_age = heartbeat timeout
    state = {"index": 0}

    def tick():
        state["index"] += 1
        now = state["index"] * 0.1
        bus.send(Message("AGENT", "SEED", "heartbeat", True, now, state["index"], 8),
                 link_available=True)
        bus.advance(now, reachable=lambda _source, _target: True)
        return bus.suspect("SEED", "AGENT", now)  # timeout -> suspicion only

    timing = _timed(tick, args.seconds)
    return {**timing, "rss_bytes": _rss_bytes(),
            "heartbeat_payload_pickled_bytes": len(pickle.dumps(
                Message("AGENT", "SEED", "heartbeat", True, 0.0, 1, 8)))}


def worker_active(args) -> dict:
    import torch
    torch.set_num_threads(1)
    from coheal.learning.observation import available
    from coheal.learning.qmix_networks import LocalController
    from coheal.learning.resource_observation import AdvertisementSettings
    from coheal.scenarios.learning_demo import make_learning_environment
    from coheal.simulation.delivered_observation import NodeTelemetry, delivered_view
    from coheal.simulation.messages import MessageSettings

    artifact, config, checkpoint = _artifact(Path(args.experiment))
    model = artifact.load(artifact.metadata)
    controller = LocalController(model, 0, seed=0)
    controller.restore_instance("R1-profile")
    env = make_learning_environment(resource_aware=True,
        advertisements=AdvertisementSettings(**config["advertisements"]),
        telemetry=MessageSettings(delay=.5, max_age=2))
    env.reset()
    for _ in range(3):  # let delivered reports arrive so the view is realistic
        env.step({"R1": 0, "R2": 0})
    observation = env.get_observations()["R1"]
    if len(observation) != len(artifact.metadata.observations):
        raise ValueError("Profile environment does not match the checkpoint observation schema")
    host = env._state.instances["R1"].role.host
    catalog = env._catalog["R1"]
    initial, bus, now = env._initial, env._report_bus, env._time

    def decide():
        view = delivered_view(initial, "R1", bus, now, host_override=host)
        mask = (True,) + tuple(available(view, "R1", action) for action in catalog)
        return controller.select(observation, mask)

    timing = _timed(decide, args.seconds)
    inference = _timed(lambda: controller.select(observation, (True,) * len(artifact.metadata.actions)),
                       max(1.0, args.seconds / 3))
    state = env._state
    report = NodeTelemetry(host, True,
        tuple(link for link in state.network.links if link.source == host),
        tuple((name, item) for name, item in state.network.resources.items() if item.host == host),
        tuple((key, amount) for key, amount in state.budgets.items() if key[0] == host),
        state.capabilities.get(host, frozenset()),
        tuple((name, service, state.service_up(name)) for name, service in state.services.items()
              if service.source == host),
        tuple((name, item, state.command_owners.get(name))
              for name, item in state.instances.items() if item.role.host == host),
        ())
    return {**timing, "inference_only_cpu_seconds_per_call": inference["cpu_seconds_per_call"],
            "rss_bytes": _rss_bytes(), "checkpoint": checkpoint,
            "telemetry_payload_pickled_bytes": len(pickle.dumps(report)),
            "observation_fields": len(observation), "torch": torch.__version__}


def worker_activation(args) -> dict:
    """Cold activation of a Seed in a fresh process (nothing imported yet)."""
    rss0, t0 = _rss_bytes(), perf_counter()
    import torch
    torch.set_num_threads(1)
    from coheal.learning.policy_artifact import RecoveryPolicyArtifact
    from coheal.learning.qmix_networks import LocalController
    t_import = perf_counter()
    stored = Path(args.image).read_bytes()
    t_read = perf_counter()
    decoded = RecoveryPolicyArtifact.deserialize(stored)
    if decoded.checksum(decoded.metadata, decoded.weights) != decoded.digest:
        raise ValueError("artifact_hash_mismatch")
    t_verify = perf_counter()
    model = decoded.load(decoded.metadata)
    controller = LocalController(model, 0, seed=0)
    controller.restore_instance("R1-replacement")
    t_load = perf_counter()
    controller.select(tuple(0.0 for _ in decoded.metadata.observations),
                      tuple(True for _ in decoded.metadata.actions))
    t_first = perf_counter()
    return {"import_runtime_seconds": t_import - t0, "read_image_seconds": t_read - t_import,
            "decode_and_verify_seconds": t_verify - t_read, "load_model_seconds": t_load - t_verify,
            "first_decision_seconds": t_first - t_load, "total_seconds": t_first - t0,
            "rss_before_bytes": rss0, "rss_after_bytes": _rss_bytes()}


WORKERS = {"bare": worker_bare, "seed": worker_seed, "active": worker_active,
           "activation": worker_activation}


def _spawn(kind: str, experiment: Path, seconds: float, image: Path | None = None) -> dict:
    command = [sys.executable, "-m", "coheal.scenarios.cost_profile", "--worker", kind,
               "--experiment", str(experiment), "--seconds", str(seconds)]
    if image is not None:
        command += ["--image", str(image)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{kind} worker failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def _summary(values: list[float]) -> dict:
    n = len(values)
    centre = mean(values)
    half = T_975.get(n, 1.96) * stdev(values) / n ** .5 if n > 1 else None
    return {"mean": centre, "ci95": None if half is None else [centre - half, centre + half],
            "n_processes": n, "values": values}


def run_cost_profile(experiment: Path, scratch: Path, *, repetitions: int = 5,
                     seconds: float = 3.0, progress=None) -> dict:
    if repetitions < 2 or seconds <= 0:
        raise ValueError("Need at least two repetitions and a positive timing window")
    log = progress or (lambda _message: None)
    from coheal.learning.policy_artifact import RecoveryPolicyArtifact  # noqa: F401 (parent only)
    artifact, _, checkpoint = _artifact(experiment)
    image = scratch / "seed_image.bin"
    image.write_bytes(artifact.serialize())
    runs = {kind: [] for kind in WORKERS}
    for repeat in range(repetitions):
        for kind in ("bare", "seed", "active", "activation"):
            log(f"[{repeat + 1}/{repetitions}] {kind}")
            runs[kind].append(_spawn(kind, experiment, seconds, image if kind == "activation" else None))
    pick = lambda kind, key: [row[key] for row in runs[kind]]
    active_cpu = _summary(pick("active", "cpu_seconds_per_call"))
    seed_cpu = _summary(pick("seed", "cpu_seconds_per_call"))
    bare = _summary(pick("bare", "rss_bytes"))
    active_rss = _summary(pick("active", "rss_bytes"))
    seed_rss = _summary(pick("seed", "rss_bytes"))
    utilization = {str(rate): {
        "active_agent_one_core_fraction": active_cpu["mean"] * rate,
        "dormant_seed_one_core_fraction": seed_cpu["mean"] * rate,
        "active_cpu_seconds_per_mission_hour": active_cpu["mean"] * rate * 3600,
        "seed_cpu_seconds_per_mission_hour": seed_cpu["mean"] * rate * 3600}
        for rate in DECISION_RATES}
    import torch
    report = {
        "label": "MEASURED laptop cost: extra active recovery agent vs dormant Recovery Seed",
        "hardware": {"system": platform.platform(), "processor": platform.processor(),
                     "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                     "torch": torch.__version__, "torch_threads": 1},
        "checkpoint": checkpoint, "repetitions": repetitions, "timing_window_seconds": seconds,
        "storage": {"serialized_policy_bytes": len(artifact.serialize()),
                    "note": "a Seed and an extra agent store the same image; only the agent also keeps it loaded in memory"},
        "cpu": {"active_seconds_per_decision": active_cpu, "seed_seconds_per_tick": seed_cpu,
                "active_inference_only_seconds": _summary(pick("active", "inference_only_cpu_seconds_per_call")),
                "ratio_active_over_seed": active_cpu["mean"] / seed_cpu["mean"],
                "utilization_by_rate_hz": utilization,
                "assumption": "one Seed heartbeat tick per agent decision (same rate)",
                "conservative_direction": "the active loop omits observation-row assembly and publishing its own report, so active cost (and the ratio) is UNDER-estimated, i.e. biased in favour of the extra agent"},
        "memory": {"bare_python_bytes": bare, "seed_process_bytes": seed_rss,
                   "active_process_bytes": active_rss,
                   "seed_above_bare_bytes": seed_rss["mean"] - bare["mean"],
                   "active_above_bare_bytes": active_rss["mean"] - bare["mean"],
                   "note": "working set of a Python process; dominated by the interpreter and PyTorch runtime, not by the 580 KB network"},
        "activation": {key: _summary(pick("activation", key)) for key in
                       ("import_runtime_seconds", "read_image_seconds", "decode_and_verify_seconds",
                        "load_model_seconds", "first_decision_seconds", "total_seconds")},
        "simulator_assumption_for_comparison": {
            "synthetic_activation_stages_seconds": 0.2 + 0.2 + 0.4 + 0.2 + 0.5,
            "synthetic_cpu_fraction_active": 0.20, "synthetic_cpu_fraction_seed": 0.02,
            "synthetic_ratio": 10.0},
        "messages": {"telemetry_payload_pickled_bytes": runs["active"][0]["telemetry_payload_pickled_bytes"],
                     "heartbeat_payload_pickled_bytes": runs["seed"][0]["heartbeat_payload_pickled_bytes"],
                     "note": "pickled Python object size, not radio bytes"},
        "not_measured": ["battery or radio energy", "embedded CPU (e.g. Raspberry Pi: future work)",
                         "non-Python runtime", "real network stack"],
        "raw": runs}
    return report


def _mb(value: float) -> str:
    return f"{value / 1_048_576:.1f} MB"


def _ci(summary: dict, scale: float = 1.0, unit: str = "") -> str:
    ci = summary["ci95"]
    return (f"{summary['mean'] * scale:.4g}{unit} [{ci[0] * scale:.4g}, {ci[1] * scale:.4g}]"
            if ci else f"{summary['mean'] * scale:.4g}{unit}")


def render_report(report: dict) -> str:
    cpu, mem, act = report["cpu"], report["memory"], report["activation"]
    lines = [f"# {report['label']}", "",
             f"Machine: {report['hardware']['processor']} ({report['hardware']['logical_cpus']} logical CPUs), "
             f"{report['hardware']['system']}, Python {report['hardware']['python']}, "
             f"PyTorch {report['hardware']['torch']} (1 thread). "
             f"{report['repetitions']} fresh processes per measurement; 95% CI over processes.", "",
             "**Measured on a laptop with this repo's Python implementation. Not energy, not an embedded CPU.**", "",
             "## CPU", "",
             "| quantity | value |", "|---|---|",
             f"| Active agent, per decision (view + mask + QMIX) | {_ci(cpu['active_seconds_per_decision'], 1e3, ' ms')} |",
             f"| … of which QMIX inference only | {_ci(cpu['active_inference_only_seconds'], 1e3, ' ms')} |",
             f"| Dormant Seed, per heartbeat tick | {_ci(cpu['seed_seconds_per_tick'], 1e6, ' µs')} |",
             f"| **Ratio active / Seed** | **{cpu['ratio_active_over_seed']:.0f}×** (simulator assumed 10×) |", "",
             f"Bias: {cpu['conservative_direction']}.", "",
             "| decisions/s | active agent (% of one core) | dormant Seed (% of one core) | active CPU-s per mission hour | Seed CPU-s per mission hour |",
             "|---|---|---|---|---|"]
    for rate, row in cpu["utilization_by_rate_hz"].items():
        lines.append(f"| {float(rate):g} | {100 * row['active_agent_one_core_fraction']:.3f}% | "
                     f"{100 * row['dormant_seed_one_core_fraction']:.5f}% | "
                     f"{row['active_cpu_seconds_per_mission_hour']:.2f} | {row['seed_cpu_seconds_per_mission_hour']:.4f} |")
    lines += ["", "## Memory (process working set)", "", "| process | bytes | above bare Python |", "|---|---|---|",
              f"| bare Python | {_mb(mem['bare_python_bytes']['mean'])} | — |",
              f"| dormant Seed | {_mb(mem['seed_process_bytes']['mean'])} | {_mb(mem['seed_above_bare_bytes'])} |",
              f"| active agent | {_mb(mem['active_process_bytes']['mean'])} | {_mb(mem['active_above_bare_bytes'])} |", "",
              f"Note: {mem['note']}.", "",
              "## Storage and messages", "",
              f"- Policy image (both store it): {report['storage']['serialized_policy_bytes']:,} bytes",
              f"- One telemetry report: {report['messages']['telemetry_payload_pickled_bytes']} bytes; "
              f"one heartbeat: {report['messages']['heartbeat_payload_pickled_bytes']} bytes (pickled Python size, not radio bytes)", "",
              "## One-time Seed activation (cold process)", "", "| stage | seconds |", "|---|---|"]
    for key, summary in act.items():
        lines.append(f"| {key.replace('_seconds', '').replace('_', ' ')} | {_ci(summary, 1, ' s')} |")
    lines += ["", f"Simulator assumed {report['simulator_assumption_for_comparison']['synthetic_activation_stages_seconds']:.1f} s "
              "for activation (excluding transfer). Most of the measured time is importing the ML runtime; "
              "a Seed that keeps the runtime pre-loaded would activate much faster but use the active agent's memory.", "",
              "## Not measured", ""] + [f"- {item}" for item in report["not_measured"]]
    return "\n".join(lines) + "\n"


def save_cost_profile(report: dict, output: Path) -> None:
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=tuple(WORKERS), required=True)
    parser.add_argument("--experiment", default="artifacts/qmix-matra-stability")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--image")
    args = parser.parse_args()
    print(json.dumps(WORKERS[args.worker](args)))


if __name__ == "__main__":
    _main()
