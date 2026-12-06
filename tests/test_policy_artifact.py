import unittest
from dataclasses import replace
from io import BytesIO

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Install the qmix extra for policy artifact tests") from None

from coheal.learning.environment import ACTIONS, ROLES
from coheal.learning.policy_artifact import (
    HistorySnapshot, PolicyMetadata, RecoveryPolicyArtifact, RESTORE_HISTORY,
    SeedPolicyRuntime, SeedVault, topology_context,
)
from coheal.learning.qmix_networks import AgentNetwork
from coheal.scenarios.learning_demo import LearningVariant, make_learning_environment
from coheal.scenarios.policy_reconstruction_demo import _play
from coheal.simulation.actions import Reconstruct, apply_action
from coheal.simulation.failures import FailureScenario
from coheal.simulation.timeline import TimedFailure


class PolicyArtifactTests(unittest.TestCase):
    def setUp(self):
        self.variant = LearningVariant(route_active=True, horizon=9)
        env = self.environment()
        self.metadata = PolicyMetadata("test-policy", env.observation_fields, ACTIONS, ROLES, 8, 16, True)
        model = AgentNetwork(len(env.observation_fields), 4, 2, 8)
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.copy_(torch.tensor([0., 1., 2., -1.]))
        output = BytesIO()
        torch.save(model.state_dict(), output)
        weights = output.getvalue()
        self.artifact = RecoveryPolicyArtifact(self.metadata, weights,
                                               RecoveryPolicyArtifact.checksum(self.metadata, weights))
        self.image = self.artifact.serialize()

    def environment(self, runtime=None, faults=()):
        return make_learning_environment(reconstruct=True, variant=self.variant, resource_aware=True,
                                         policy_bootstrap=runtime, additional_failures=faults)

    def runtime(self, image, *, history=None, cap=None, **kwargs):
        size = len(self.image) + len(history or b"")
        return SeedPolicyRuntime(self.metadata, {"S5": SeedVault(image, size, history, "seed_storage")},
                                 {"D5": size if cap is None else cap, "D2": size}, **kwargs)

    def test_serialization_hash_and_compatibility(self):
        decoded = RecoveryPolicyArtifact.deserialize(self.image)
        self.assertEqual(decoded, self.artifact)
        torch.testing.assert_close(decoded.load(self.metadata).output.bias, torch.tensor([0., 1., 2., -1.]))
        with self.assertRaisesRegex(ValueError, "hash_mismatch"):
            replace(decoded, weights=decoded.weights + b"x").load(self.metadata)
        for mismatch in (replace(self.metadata, hidden=10), replace(self.metadata, normalization="other"),
                         replace(self.metadata, actions=ACTIONS[::-1])):
            with self.assertRaisesRegex(ValueError, "schema_mismatch"):
                decoded.load(mismatch)

    def test_hash_valid_but_invalid_tensor_shape_is_rejected(self):
        model = AgentNetwork(len(self.metadata.observations), 4, 2, 9)
        buffer = BytesIO()
        torch.save(model.state_dict(), buffer)
        weights = buffer.getvalue()
        artifact = RecoveryPolicyArtifact(self.metadata, weights,
                                         RecoveryPolicyArtifact.checksum(self.metadata, weights))
        with self.assertRaisesRegex(ValueError, "invalid_weight_tensors"):
            artifact.load(self.metadata)

    def test_actual_loaded_controller_and_accounting_after_reconstruction(self):
        runtime = self.runtime(self.image)
        env = self.environment(runtime)
        result = _play(env, self.artifact, runtime, self.metadata)
        self.assertEqual(set(result["instances"]), {"R1", "R2"})
        self.assertEqual(result["command_owners"], {"R1": "R1-replacement", "R2": "R2-original"})
        self.assertEqual(result["final_mission_availability"], 1)
        for row in result["decisions"]:
            if row["role"] == "R1" and row["instance"] == "R1-original":
                self.assertEqual(row["action"], 0)
        receipt = next(event for event in result["events"] if event["kind"] == "policy_bootstrap")
        activation = next(event for event in result["events"] if event["kind"] == "reconstructed")
        self.assertEqual((receipt["transfer_bytes"], activation["bytes"], activation["energy"]),
                         (len(self.image), 0, 1))
        self.assertFalse(receipt["history_restored"])
        env.reset()
        self.assertFalse(runtime.controllers)

    def test_missing_corrupt_storage_and_authority_fail_closed(self):
        for image, capacity, reason in (
            (None, None, "policy_image_missing"),
            (replace(self.artifact, weights=b"corrupt").serialize(), None, "artifact_hash_mismatch"),
            (self.image, 1, "replacement_storage_insufficient"),
        ):
            with self.subTest(reason=reason):
                runtime = self.runtime(image, cap=capacity)
                result = _play(self.environment(runtime), self.artifact, runtime, self.metadata)
                self.assertEqual(result["instances"]["R1"]["instance"], "R1-original")
                self.assertEqual(result["energy"], 0)
                self.assertTrue(any(event.get("reason") == reason for event in result["events"]))
                self.assertFalse(runtime.controllers)
        faults = (TimedFailure(0, FailureScenario("revoked", revoke_bootstrap_authority=True)),)
        runtime = self.runtime(self.image)
        result = _play(self.environment(runtime, faults), self.artifact, runtime, self.metadata)
        self.assertFalse(runtime.controllers)
        self.assertFalse(next(e for e in result["events"] if e["kind"] == "bootstrap_preflight")["authorized"])

    def test_verified_history_requires_age_role_model_and_context(self):
        state = self.environment().get_global_state()["snapshot"]
        action = Reconstruct("remote", "S5", "R1", "D2", "R1-other")
        transition = apply_action(state, action)
        self.assertTrue(transition.success)
        context = topology_context(transition.state, action.host)
        snapshot = HistorySnapshot("R1", self.artifact.digest, context, 0, 2, (.25,) * 8)
        history = snapshot.serialize()
        runtime = self.runtime(self.image, history=history, strategy=RESTORE_HISTORY)
        result = runtime(action, transition.state, 2)
        self.assertTrue(result["history_restored"])
        self.assertEqual(result["network_bytes"], len(self.image) + len(history))
        controller = runtime.controllers[action.instance_id]
        self.assertEqual(controller.previous, 2)
        torch.testing.assert_close(controller.memory, torch.full((1, 8), .25))
        for altered in (replace(snapshot, role="R2"), replace(snapshot, captured=-10),
                        replace(snapshot, context="other"), replace(snapshot, artifact_digest="old")):
            rejected = self.runtime(self.image, history=altered.serialize(), strategy=RESTORE_HISTORY)
            self.assertFalse(rejected(action, transition.state, 2)["loaded"])
            self.assertFalse(rejected.controllers)
