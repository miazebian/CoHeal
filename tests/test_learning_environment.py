import unittest
from dataclasses import replace

from coheal.learning.environment import ACTIONS
from coheal.scenarios.learning_demo import make_learning_environment, run_learning_demo
from coheal.simulation.failures import FailureScenario
from coheal.simulation.timeline import TimedFailure


class LearningEnvironmentTests(unittest.TestCase):
    def test_hidden_remote_state_cannot_change_observation_or_mask(self):
        env = make_learning_environment()
        expected = env.get_observations(), env.get_available_actions()
        original = env._initial
        env._initial = replace(original, budgets={**original.budgets, ("D3", "energy"): 4})
        env.reset()
        self.assertEqual((env.get_observations(), env.get_available_actions()), expected)
        index = env.observation_fields.index("node:D3:energy")
        self.assertTrue(all(row[index] == -1 for row in env.get_observations().values()))
        self.assertNotEqual(env.get_observations()["R1"][0], 0)

    def test_local_authority_and_fixed_numeric_shape(self):
        env = make_learning_environment(authorized=False)
        self.assertEqual(env.get_available_actions()["R2"], (True, False, False, False))
        self.assertEqual(len(ACTIONS), 4)
        self.assertTrue(all(len(row) == len(env.observation_fields) for row in env.get_observations().values()))
        self.assertTrue(all(isinstance(value, float) for row in env.get_observations().values() for value in row))
        env.step({"R1": 0, "R2": 1})
        self.assertEqual(env.get_global_state()["trajectory"][-1]["reward_components"]["rejection"], -.5)

    def test_two_roles_cooperate_with_delayed_effects_and_reward_accounting(self):
        env = make_learning_environment()
        self.assertEqual(env.get_available_actions()["R1"], (True, False, False, False))
        _, reward, _, mask = env.step({"R1": 0, "R2": 1})
        self.assertTrue(mask["R1"][2])
        self.assertEqual(reward, .25)
        for actions in ({"R1": 2, "R2": 0}, {"R1": 0, "R2": 0}):
            env.step(actions)
            self.assertEqual(env.get_global_state()["trajectory"][-1]["mission_availability"], .25)
        env.step({"R1": 0, "R2": 0})
        row = env.get_global_state()["trajectory"][-1]
        self.assertEqual(row["reward_components"], {
            "mission": .75, "links": .5, "restoration": .5, "energy": -.5,
            "communication": -.25, "rejection": 0,
        })
        self.assertEqual(row["reward"], 1)
        self.assertEqual(row["mission_loss"], 3)

    def test_seed_reconstruction_keeps_logical_slots_and_clears_old_ai_health(self):
        case = run_learning_demo()["episodes"]["seed_recovery"]
        self.assertEqual(set(case["final_instances"]), {"R1", "R2"})
        self.assertEqual(case["final_instances"]["R1"], "R1-replacement")
        reconstructed = next(event for event in case["events"] if event["kind"] == "reconstructed")
        self.assertEqual(reconstructed["time"], 5)
        self.assertFalse(reconstructed["restored"])
        observations = case["trajectory"][4]["next_observations"]
        self.assertEqual(observations["R1"][3], -1)

    def test_simultaneous_relay_conflict_is_deterministic(self):
        env = make_learning_environment(shared_assignment=True)
        env.step({"R1": 0, "R2": 1})
        masks = env.get_available_actions()
        self.assertTrue(masks["R1"][2] and masks["R2"][2])
        env.step({"R2": 2, "R1": 2})
        events = env.get_global_state()["trajectory"][-1]["events"]
        self.assertEqual([(event["action"], event["kind"]) for event in events],
                         [("R1_relay", "started"), ("R2_relay", "rejected")])
        self.assertEqual(events[1]["reason"], "conflict")

    def test_completion_revalidates_under_intervening_failure(self):
        fault = TimedFailure(2, FailureScenario("D5_failed", failed_uavs=frozenset({"D5"})))
        env = make_learning_environment(additional_failures=(fault,))
        env.step({"R1": 0, "R2": 1})
        env.step({"R1": 2, "R2": 0})
        env.step({"R1": 0, "R2": 0})
        env.step({"R1": 0, "R2": 0})
        row = env.get_global_state()["trajectory"][-1]
        self.assertEqual(row["events"][0]["kind"], "rejected")
        self.assertEqual(row["reward_components"]["energy"], 0)
        self.assertFalse(row["mission_services"]["relay"])

    def test_reset_and_seeded_validation_are_reproducible(self):
        env = make_learning_environment()
        before = env.get_observations()
        env.step({"R1": 0, "R2": 1})
        self.assertEqual(env.reset(), before)
        self.assertEqual(env.get_global_state()["trajectory"], [])
        self.assertEqual(run_learning_demo(seed=11), run_learning_demo(seed=11))
