import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Install the qmix extra for resource observation tests") from None

from coheal.learning.policies import resource_rule
from coheal.learning.qmix import QMIXConfig
from coheal.learning.qmix_runner import evaluate, train
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.scenarios.learning_demo import make_learning_environment
from coheal.scenarios.qmix_scenarios import scenario_split
from coheal.simulation.failures import FailureScenario
from coheal.simulation.timeline import TimedFailure

NOOP = {"R1": 0, "R2": 0}


class ResourceObservationTests(unittest.TestCase):
    def setUp(self):
        self.case = scenario_split("held_out", 6, 23, benchmark=True)[3]

    def row(self, env, role):
        return dict(zip(env.observation_fields, env.get_observations()[role]))

    def test_cost_aliasing_shape_and_normalization(self):
        free = replace(self.case, variant=replace(self.case.variant, fast_route_energy=0))
        self.assertEqual(self.case.environment().get_observations(), free.environment().get_observations())
        priced = self.case.environment(resource_aware=True)
        cheap = free.environment(resource_aware=True)
        self.assertEqual(priced.observation_fields, cheap.observation_fields)
        self.assertEqual(priced.get_available_actions(), cheap.get_available_actions())
        self.assertEqual(self.row(priced, "R1")["quote:1:energy"], .25)
        self.assertEqual(self.row(cheap, "R1")["quote:1:energy"], 0)
        self.assertEqual(self.row(priced, "R1")["quote:1:seconds"], .5 / 8)
        self.assertEqual(self.row(priced, "R1")["quote:1:budget"], .25)
        self.assertEqual(self.row(priced, "R2")["quote:1:budget_known"], 0)
        self.assertTrue(all(-1 <= value <= 1 for row in priced.get_observations().values() for value in row))

    def test_scoped_rule_and_fast_route_advantage_when_plentiful(self):
        def run(energy, first):
            case = replace(self.case, variant=replace(self.case.variant, relay_energy=energy))
            env = case.environment(resource_aware=True)
            initial = resource_rule(env.get_observations()["R1"], env.get_available_actions()["R1"],
                                    env.observation_fields)
            self.assertEqual(initial, int(energy >= 2))
            env.step(first)
            done = False
            while not done:
                masks = env.get_available_actions()
                _, _, done, _ = env.step({"R1": 0, "R2": 2 if masks["R2"][2] else 0})
            return env.get_global_state()["mission_loss"]

        self.assertLess(run(3, {"R1": 1, "R2": 0}), run(3, {"R1": 0, "R2": 1}))

    def test_advertisement_delay_and_stale_budget(self):
        env = self.case.environment(resource_aware=True, advertisements=AdvertisementSettings())
        self.assertEqual(self.row(env, "R2")["peer_route:valid"], 0)
        env.step({"R1": 1, "R2": 0})
        view = self.row(env, "R2")
        self.assertEqual(view["peer_route:age"], 1 / 3)
        self.assertEqual(view["peer_route:budget"], .25)
        self.assertEqual(view["quote:2:budget"], 0)
        env.step(NOOP)
        self.assertEqual(self.row(env, "R2")["peer_route:budget"], 0)

    def test_partition_expires_cached_information_and_drops_packets(self):
        fault = TimedFailure(2, FailureScenario(
            "local_partition", failed_links=frozenset({("D4", "D2"), ("D2", "D4")}),
        ))
        env = make_learning_environment(variant=replace(self.case.variant, failure_time=0),
                                        additional_failures=(fault,), resource_aware=True,
                                        advertisements=AdvertisementSettings())
        env.step(NOOP)
        self.assertEqual(self.row(env, "R2")["peer_route:valid"], 1)
        env.step(NOOP)
        self.assertEqual(self.row(env, "R2")["peer_route:age"], 2 / 3)
        env.step(NOOP)
        self.assertEqual(self.row(env, "R2")["peer_route:valid"], 0)
        self.assertEqual(self.row(env, "R2")["peer_route:budget"], -1)
        self.assertTrue(any(event["kind"] == "advertisement_dropped"
                            for event in env.get_global_state()["events"]))

    def test_deterministic_loss_accounts_bytes_without_disclosing_payload(self):
        env = self.case.environment(resource_aware=True, advertisements=AdvertisementSettings(drop_every=1))
        env.step(NOOP)
        self.assertEqual(self.row(env, "R2")["peer_route:valid"], 0)
        events = env.get_global_state()["events"]
        self.assertEqual(sum(event.get("bytes", 0) for event in events), 24)

    def test_hidden_global_inventory_cannot_change_local_inputs(self):
        env = make_learning_environment(resource_aware=True)
        original = env.get_observations()
        env._initial = replace(env._initial, budgets={**env._initial.budgets, ("D3", "energy"): 100})
        self.assertEqual(env.reset(), original)

    def test_checkpoint_schema_mismatch_is_explicit(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            train(output, 2, 7, QMIXConfig(batch_size=2))
            with self.assertRaisesRegex(ValueError, "observation schema"):
                evaluate(output / "model.pt", 101, resource_aware=True)
