"""Small repeatable CPU profile of the selected Phase 09A inference artifact."""

import ctypes
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
from statistics import mean, pstdev
from time import perf_counter, process_time

import torch

from coheal.learning.policy_artifact import RecoveryPolicyArtifact
from coheal.learning.qmix_networks import LocalController
from coheal.simulation.messages import Message, MessageBus, MessageSettings


def _rss_bytes() -> int | None:
    if os.name != "nt":
        try:
            import resource
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return value * (1024 if platform.system() != "Darwin" else 1)
        except ImportError:
            return None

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
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
    ok = get_memory(get_process(), ctypes.byref(counters), counters.cb)
    return int(counters.WorkingSetSize) if ok else None


def profile_selected_controller(experiment: Path, *, repetitions: int = 5,
                                warmup: int = 20, inferences: int = 100,
                                decision_hz: tuple[float, ...] = (1, 5, 10)) -> dict:
    if min(repetitions, warmup, inferences) <= 0 or any(hz <= 0 for hz in decision_hz):
        raise ValueError("Profile counts and decision rates must be positive")
    torch.set_num_threads(1)
    run = experiment / "MATRA_INSPIRED_CAPACITY" / "seed-7"
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    chosen = next(row for row in history["history"] if row["episode"] == history["selected_episode"])
    checkpoint = run / chosen["checkpoint"]
    artifact = RecoveryPolicyArtifact.from_checkpoint(checkpoint,
                                                        f"capacity-seed7-episode{chosen['episode']}")
    encoded = artifact.serialize()
    expected = artifact.metadata
    baseline_rss = _rss_bytes()
    verification = []
    initialization = []
    for _ in range(repetitions):
        start = perf_counter()
        decoded = RecoveryPolicyArtifact.deserialize(encoded)
        if decoded.checksum(decoded.metadata, decoded.weights) != decoded.digest:
            raise ValueError("artifact_hash_mismatch")
        verification.append(perf_counter() - start)
        start = perf_counter()
        model = decoded.load(expected)
        initialization.append(perf_counter() - start)
    loaded_rss = _rss_bytes()
    controller = LocalController(model, 0, seed=0)
    controller.restore_instance("R1-profile")
    observation = tuple(0.0 for _ in expected.observations)
    mask = tuple(True for _ in expected.actions)
    for _ in range(warmup):
        controller.select(observation, mask)
    cpu, wall = [], []
    for _ in range(repetitions):
        cpu_start, wall_start = process_time(), perf_counter()
        for _ in range(inferences):
            controller.select(observation, mask)
        cpu.append((process_time() - cpu_start) / inferences)
        wall.append((perf_counter() - wall_start) / inferences)
    cpu_mean = mean(cpu)
    monitoring_cpu = []
    for _ in range(repetitions):
        bus = MessageBus(MessageSettings(delay=0, max_age=2))
        start = process_time()
        for index in range(inferences):
            bus.send(Message("D2", "D1", "heartbeat", True, index / 10, index + 1, 8),
                     link_available=True)
            bus.advance(index / 10, reachable=lambda _source, _target: True)
            bus.observe("D1", "D2", "heartbeat", index / 10)
        monitoring_cpu.append((process_time() - start) / inferences)
    return {"hardware": {"system": platform.platform(), "processor": platform.processor(),
                          "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                          "torch": torch.__version__, "torch_threads": torch.get_num_threads()},
            "checkpoint": str(checkpoint), "selected_episode": chosen["episode"],
            "serialized_policy_bytes": len(encoded), "checkpoint_bytes": checkpoint.stat().st_size,
            "process_rss_before_bytes": baseline_rss, "process_rss_after_load_bytes": loaded_rss,
            "process_rss_delta_bytes": (loaded_rss - baseline_rss if baseline_rss is not None
                                        and loaded_rss is not None else None),
            "repetitions": repetitions, "warmup_inferences": warmup,
            "timed_inferences_per_repeat": inferences,
            "verification_seconds": verification, "model_initialization_seconds": initialization,
            "inference_cpu_seconds_per_call": cpu, "inference_wall_seconds_per_call": wall,
            "inference_cpu_mean_seconds": cpu_mean, "inference_cpu_std_seconds": pstdev(cpu),
            "one_core_utilization_by_decisions_per_second":
                {str(hz): min(1.0, cpu_mean * hz) for hz in decision_hz},
            "standby_storage_bytes": len(encoded),
            "standby_heartbeat_bytes": 8,
            "standby_monitor_cpu_seconds_per_heartbeat": monitoring_cpu,
            "standby_monitor_scope": "synthetic message bus send/deliver/observe only; excludes network stack and sensors",
            "energy": "not inferred from CPU time or utilization"}
