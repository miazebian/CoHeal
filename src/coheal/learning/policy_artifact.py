"""Inference-only, hash-verified QMIX policy artifacts and Seed-local storage."""

import base64
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path

import torch

from coheal.learning.environment import ACTIONS, ROLES
from coheal.learning.qmix_networks import AgentNetwork, LocalController

NORMALIZATION = "coheal-local-v1:unknown=-1;energy/4;duration/8;bytes/128;age/horizon-or-expiry"
RESET_HISTORY = "RESET_HISTORY"
RESTORE_HISTORY = "RESTORE_HISTORY"


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class PolicyMetadata:
    version: str
    observations: tuple[str, ...]
    actions: tuple[str, ...]
    roles: tuple[str, ...]
    hidden: int
    mixer_hidden: int
    previous_action: bool
    normalization: str = NORMALIZATION
    architecture: str = "shared-gru-qmix-v1"

    @classmethod
    def from_config(cls, config: dict, version: str) -> "PolicyMetadata":
        return cls(version, tuple(config["observation_fields"]), tuple(config["actions"]),
                   tuple(config["roles"]), config["config"]["agent_hidden"],
                   config["config"]["mixer_hidden"], config["config"]["previous_action"])


@dataclass(frozen=True)
class RecoveryPolicyArtifact:
    metadata: PolicyMetadata
    weights: bytes
    digest: str

    @staticmethod
    def checksum(metadata: PolicyMetadata, weights: bytes) -> str:
        return sha256(_json(asdict(metadata)) + b"\0" + weights).hexdigest()

    @classmethod
    def from_checkpoint(cls, path: Path, version: str) -> "RecoveryPolicyArtifact":
        config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
        data = torch.load(path, map_location="cpu", weights_only=True)
        if config["format"] != 1 or data["format"] != 1:
            raise ValueError("unsupported_checkpoint_format")
        metadata = PolicyMetadata.from_config(config, version)
        dimensions = config["dimensions"]
        if (dimensions[0], dimensions[2], dimensions[3]) != (
            len(metadata.observations), len(metadata.actions), len(metadata.roles)
        ):
            raise ValueError("checkpoint_dimensions_mismatch")
        buffer = BytesIO()
        torch.save(data["agent"], buffer)
        weights = buffer.getvalue()
        return cls(metadata, weights, cls.checksum(metadata, weights))

    def serialize(self) -> bytes:
        return _json({"format": 1, "metadata": asdict(self.metadata),
                      "weights": base64.b64encode(self.weights).decode(), "sha256": self.digest})

    @classmethod
    def deserialize(cls, data: bytes) -> "RecoveryPolicyArtifact":
        record = json.loads(data)
        if record["format"] != 1:
            raise ValueError("unsupported_artifact_format")
        metadata = record["metadata"]
        for key in ("observations", "actions", "roles"):
            metadata[key] = tuple(metadata[key])
        return cls(PolicyMetadata(**metadata), base64.b64decode(record["weights"], validate=True),
                   record["sha256"])

    def load(self, expected: PolicyMetadata) -> AgentNetwork:
        if self.digest != self.checksum(self.metadata, self.weights):
            raise ValueError("artifact_hash_mismatch")
        if (self.metadata != expected or expected.normalization != NORMALIZATION
                or expected.architecture != "shared-gru-qmix-v1"
                or expected.actions != ACTIONS or expected.roles != ROLES):
            raise ValueError("policy_schema_mismatch")
        model = AgentNetwork(len(expected.observations), len(expected.actions), len(expected.roles),
                             expected.hidden, expected.previous_action)
        try:
            weights = torch.load(BytesIO(self.weights), map_location="cpu", weights_only=True)
            if (set(weights) != set(model.state_dict()) or any(
                not isinstance(tensor, torch.Tensor) or tensor.dtype != model.state_dict()[key].dtype
                or not torch.isfinite(tensor).all() for key, tensor in weights.items()
            )):
                raise ValueError("invalid_weight_tensors")
            model.load_state_dict(weights, strict=True)
        except Exception as error:
            raise ValueError("invalid_weight_tensors") from error
        return model.eval()


def topology_context(state, host: str) -> str:
    network = state.network
    return sha256(_json({
        "host": host, "nodes": sorted((name, item.operational) for name, item in network.nodes.items()),
        "links": sorted((link.source, link.target, link.delivery_ratio, link.latency_ms) for link in network.links),
        "physical_links": sorted((link.source, link.target, link.delivery_ratio, link.latency_ms)
                                 for link in state.physical_links),
        "budgets": sorted((node, resource, amount) for (node, resource), amount in state.budgets.items()),
        "thresholds": (network.minimum_delivery_ratio, network.maximum_link_latency_ms),
        "resources": sorted((name, item.host, item.operational) for name, item in network.resources.items()),
        "tasks": sorted((name, item.provider, sorted(item.task.responsible_role_ids))
                        for name, item in state.services.items()),
    })).hexdigest()


@dataclass(frozen=True)
class HistorySnapshot:
    role: str
    artifact_digest: str
    context: str
    captured: float
    previous_action: int
    memory: tuple[float, ...]

    def serialize(self) -> bytes:
        body = asdict(self)
        return _json({"body": body, "sha256": sha256(_json(body)).hexdigest()})

    @classmethod
    def verify(cls, data: bytes, artifact: RecoveryPolicyArtifact, role: str, context: str,
               time: float, max_age: float) -> "HistorySnapshot":
        payload = json.loads(data)
        body = payload["body"]
        if payload["sha256"] != sha256(_json(body)).hexdigest():
            raise ValueError("history_hash_mismatch")
        snapshot = cls(**{**body, "memory": tuple(body["memory"])})
        if (snapshot.role != role or snapshot.artifact_digest != artifact.digest or snapshot.context != context
                or not 0 <= time - snapshot.captured <= max_age
                or type(snapshot.previous_action) is not int
                or not -1 <= snapshot.previous_action < len(artifact.metadata.actions)
                or len(snapshot.memory) != artifact.metadata.hidden
                or not all(isfinite(value) for value in snapshot.memory)):
            raise ValueError("history_incompatible_or_stale")
        return snapshot


@dataclass(frozen=True)
class SeedVault:
    artifact: bytes | None
    capacity_bytes: int
    history: bytes | None = None
    storage_dependency: str | None = None


class SeedPolicyRuntime:
    def __init__(self, expected: PolicyMetadata, vaults: dict[str, SeedVault],
                 host_storage: dict[str, int], *, strategy: str = RESET_HISTORY, max_age: float = 5) -> None:
        if strategy not in (RESET_HISTORY, RESTORE_HISTORY) or not isfinite(max_age) or max_age < 0:
            raise ValueError("Invalid history restoration configuration")
        self.expected = expected
        self.vaults = dict(vaults)
        self.host_storage = dict(host_storage)
        self.strategy = strategy
        self.max_age = max_age
        self.reset()

    def reset(self) -> None:
        self.controllers: dict[str, LocalController] = {}
        self.allocations: dict[str, tuple[str, int, str]] = {}

    def __call__(self, action, state, time: float) -> dict:
        vault = self.vaults.get(action.seed_id)
        receipt = {"loaded": False, "seed": action.seed_id, "role": action.role_id,
                   "host": action.host, "authorized": state.bootstrap_permits.permits(action.role_id, action.host),
                   "strategy": self.strategy, "transfer_bytes": 0, "network_bytes": 0}
        try:
            if not receipt["authorized"]:
                raise ValueError("authority_missing")
            if vault is None or vault.artifact is None:
                raise ValueError("policy_image_missing")
            if vault.storage_dependency:
                resource = state.network.resources.get(vault.storage_dependency)
                if (resource is None or resource.host != state.seeds[action.seed_id].host
                        or not resource.operational or not state.network.is_operational(resource.host)):
                    raise ValueError("seed_storage_unavailable")
            artifact = RecoveryPolicyArtifact.deserialize(vault.artifact)
            receipt.update(artifact_sha256=artifact.digest, policy_version=artifact.metadata.version)
            stored = len(vault.artifact) + len(vault.history or b"")
            receipt["seed_storage_bytes"] = stored
            if stored > vault.capacity_bytes:
                raise ValueError("seed_storage_insufficient")
            history_bytes = vault.history if self.strategy == RESTORE_HISTORY else None
            transfer = len(vault.artifact) + len(history_bytes or b"")
            occupied = sum(size for role, (host, size, _) in self.allocations.items()
                           if host == action.host and role != action.role_id)
            if transfer + occupied > self.host_storage.get(action.host, 0):
                raise ValueError("replacement_storage_insufficient")
            model = artifact.load(self.expected)
            history = None
            if self.strategy == RESTORE_HISTORY:
                if history_bytes is None:
                    raise ValueError("history_missing")
                history = HistorySnapshot.verify(history_bytes, artifact, action.role_id,
                                                 topology_context(state, action.host), time, self.max_age)
            controller = LocalController(model, ROLES.index(action.role_id), seed=0)
            controller.restore_instance(action.instance_id,
                                        torch.tensor([history.memory]) if history else None,
                                        history.previous_action if history else -1)
        except (ValueError, TypeError, KeyError, UnicodeError) as error:
            return {**receipt, "reason": str(error)}
        retired = self.allocations.get(action.role_id)
        if retired:
            self.controllers.pop(retired[2], None)
        self.allocations[action.role_id] = (action.host, transfer, action.instance_id)
        self.controllers[action.instance_id] = controller
        source_host = state.seeds[action.seed_id].host
        return {**receipt, "loaded": True, "transfer_bytes": transfer,
                "network_bytes": transfer if source_host != action.host else 0,
                "seed_host": source_host, "replacement_storage_bytes": transfer,
                "reason": "verified_policy_loaded", "history_restored": history is not None,
                # Integrity is a provenance result, never a behavioral-health verdict.
                "artifact_integrity": "VERIFIED", "ai_health": "UNKNOWN",
                "monitor_state": "FRESH_INSTANCE"}
