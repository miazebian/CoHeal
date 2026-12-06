"""Time-aware demonstration of a Seed installing a real selected QMIX policy."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from coheal.core.dependencies import operationally_available
from coheal.learning.environment import ROLES
from coheal.learning.policy_artifact import (
    HistorySnapshot, PolicyMetadata, RecoveryPolicyArtifact, RESET_HISTORY, RESTORE_HISTORY,
    SeedPolicyRuntime, SeedVault, topology_context,
)
from coheal.learning.qmix_networks import LocalController
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.scenarios.learning_demo import make_learning_environment
from coheal.scenarios.qmix_scenarios import Scenario
from coheal.simulation.failures import FailureScenario
from coheal.simulation.timeline import TimedFailure


def _play(env, artifact, runtime, expected):
    """Execution loop accesses only local role data and installed local controllers."""
    if env.observation_fields != expected.observations:
        raise ValueError("runtime_observation_schema_mismatch")
    env.reset()
    model = artifact.load(expected)
    controllers = {role: LocalController(model, index, seed=index) for index, role in enumerate(ROLES)}
    for role, controller in controllers.items():
        controller.restore_instance(env.get_local_instance_id(role))
    decisions = []
    done = False
    while not done:
        observations = env.get_observations()
        masks = env.get_available_actions()
        joint = {}
        for role in ROLES:
            instance = env.get_local_instance_id(role)
            if controllers[role].instance != instance:
                controllers[role] = runtime.controllers[instance]
            joint[role] = controllers[role].select(observations[role], masks[role])
            decisions.append({"role": role, "instance": instance, "decision": len(decisions) // 2,
                              "mask": masks[role], "relay_actionable": masks[role][2],
                              "action": joint[role], "q_values": controllers[role].last_values})
        _, _, done, _ = env.step(joint)
    central = env.get_global_state()
    state = central["snapshot"]
    events = central["events"]
    return {
        "decisions": decisions, "events": events,
        "mission_loss": central["mission_loss"],
        "final_mission_availability": central["trajectory"][-1]["mission_availability"],
        "restoration_times": [event["time"] for event in events if event.get("restored")],
        "instances": {role: {"instance": item.instance_id, "host": item.role.host,
                            "operational": operationally_available(item.role, state.network)}
                      for role, item in state.instances.items()},
        "command_owners": dict(state.command_owners),
        "energy": sum(event.get("energy", 0) for event in events),
        "communication_bytes": sum(event.get("bytes", 0) for event in events),
    }


def run_reconstruction_demo(experiment: Path, design_path: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    start = perf_counter()
    directory = experiment / "MATRA_INSPIRED_CAPACITY"
    records = {}
    for seed in (7, 19, 31):
        run = directory / f"seed-{seed}"
        history = json.loads((run / "history.json").read_text(encoding="utf-8"))
        checkpoint = next(row for row in history["history"] if row["episode"] == history["selected_episode"])
        records[str(seed)] = {"episode": checkpoint["episode"], "checkpoint": str(run / checkpoint["checkpoint"]),
                              "validation_successes": checkpoint["validation_successes"],
                              "validation_loss": checkpoint["validation_loss"]}
    chosen = records["7"]
    checkpoint = Path(chosen["checkpoint"])
    config = json.loads(checkpoint.with_name("config.json").read_text(encoding="utf-8"))
    version = f"capacity-seed7-episode{chosen['episode']}"
    expected = PolicyMetadata.from_config(config, version)
    if (expected.hidden, expected.mixer_hidden) != (128, 64):
        raise ValueError("The selected checkpoint is outside the requested capacity arm")
    artifact = RecoveryPolicyArtifact.from_checkpoint(checkpoint, version)
    encoded = artifact.serialize()
    design = json.loads(design_path.read_text(encoding="utf-8"))
    case = next(Scenario.from_record(row) for row in design["suites"]["held_out"] if row["name"] == "held_out-001")
    ads = AdvertisementSettings(**config["advertisements"]) if config.get("advertisements") else None

    def make(spec=case, runtime=None, faults=()):
        return make_learning_environment(reconstruct=spec.reconstruct, variant=spec.variant,
                                         resource_aware=True, advertisements=ads,
                                         policy_bootstrap=runtime, additional_failures=faults)

    # Create an independent archival fixture on the same topology and target host.
    # Its clock is re-based as a prior run, one second before the new episode.
    prior = make()
    while prior.get_local_instance_id("R1") == "R1-original":
        _, _, done, _ = prior.step({"R1": 0, "R2": 0})
        if done:
            raise ValueError("Historical context fixture did not reach a replacement")
    archive = LocalController(artifact.load(expected), 0, seed=0)
    archive.select(prior.get_observations()["R1"], prior.get_available_actions()["R1"])
    backing = prior.get_global_state()["snapshot"]
    snapshot = HistorySnapshot("R1", artifact.digest, topology_context(backing, "D5"),
                               -1, archive.previous, tuple(archive.memory[0].tolist()))
    encoded_history = snapshot.serialize()
    broken = replace(artifact, weights=artifact.weights[:-1] + bytes([artifact.weights[-1] ^ 1]))
    incompatible = replace(artifact.metadata, hidden=64)
    wrong_schema = RecoveryPolicyArtifact(incompatible, artifact.weights,
                                          artifact.checksum(incompatible, artifact.weights))
    output.mkdir(parents=True, exist_ok=False)
    (output / "seed-policy.json").write_bytes(encoded)
    (output / "seed-history.json").write_bytes(encoded_history)
    scenarios = {}

    def run(name, image=encoded, *, history=encoded_history, strategy=RESET_HISTORY, space=None,
            faults=(), spec=case):
        capacity = len(encoded) + len(encoded_history)
        runtime = SeedPolicyRuntime(expected, {"S5": SeedVault(image, capacity, history, "seed_storage")},
                                    {"D5": capacity if space is None else space}, strategy=strategy,
                                    max_age=10)
        scenarios[name] = _play(make(spec, runtime, faults), artifact, runtime, expected)

    run("reset_history")
    run("restore_history", strategy=RESTORE_HISTORY)
    run("missing_history", history=None, strategy=RESTORE_HISTORY)
    run("missing_image", None)
    run("corrupt_image", broken.serialize())
    run("incompatible_architecture", wrong_schema.serialize())
    run("insufficient_storage", space=1)
    run("missing_authority", faults=(TimedFailure(0, FailureScenario("permit_revoked",
                                                                     revoke_bootstrap_authority=True)),))
    run("seed_unavailable", faults=(TimedFailure(0, FailureScenario("seed_storage_lost",
                                             unavailable_resources=frozenset({"seed_storage"}))),))
    run("loaded_without_restoration", spec=replace(case, variant=replace(case.variant, relay_energy=1)))
    # A fault-free control uses the same environment with the triggering outage beyond the horizon.
    run("normal_policy", spec=replace(case, reconstruct=False,
                                     variant=replace(case.variant, failure_time=case.variant.horizon + 1)))
    result = {"label": "SYNTHETIC VALIDATION DATA", "validation_selected": records,
              "deployed_policy": asdict(expected), "artifact_sha256": artifact.digest,
              "artifact_bytes": len(encoded), "history_bytes": len(encoded_history),
              "runtime_seconds": perf_counter() - start, "cases": scenarios}
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
