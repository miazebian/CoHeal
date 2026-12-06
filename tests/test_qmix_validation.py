import unittest
from dataclasses import asdict
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Install the qmix extra for validation tests") from None

from coheal.learning.environment import RewardWeights
from coheal.learning.qmix_networks import AgentNetwork
from coheal.learning.qmix_runner import central_features, play
from coheal.scenarios.learning_demo import LearningVariant, make_learning_environment
from coheal.scenarios.qmix_scenarios import SPLITS, Scenario, scenario_split
from coheal.simulation.timeline import Durations


class QMIXValidationTests(unittest.TestCase):
    def test_fractional_fault_charges_exact_outage_and_preserves_restoration_term(self):
        spec = LearningVariant(failure_time=.25, route_active=True,
                               durations=Durations(relay_reassignment=1, service_configuration=.5))
        original = make_learning_environment(variant=spec)
        aware = make_learning_environment(variant=spec, weights=RewardWeights(outage=2))
        _, without, _, _ = original.step({"R1": 0, "R2": 0})
        _, with_penalty, _, mask = aware.step({"R1": 0, "R2": 0})
        self.assertAlmostEqual(without - with_penalty, 2 * .75 * .75)
        self.assertTrue(mask["R1"][2])
        for env in (original, aware):
            env.step({"R1": 2, "R2": 0})
            env.step({"R1": 0, "R2": 0})
        left, right = (env.get_global_state()["trajectory"][-1] for env in (original, aware))
        self.assertEqual(right["outage_seconds"], .375)
        self.assertEqual(left["reward_components"]["restoration"],
                         right["reward_components"]["restoration"])
        self.assertAlmostEqual(left["reward"] - right["reward"], .75)

    def test_split_reproduction_schema_and_recovery_witnesses(self):
        suites = [scenario_split(split, 6, 23) for split in SPLITS]
        self.assertEqual(suites, [scenario_split(split, 6, 23) for split in SPLITS])
        self.assertEqual(len({case.variant for suite in suites for case in suite}), 18)
        schemas = set()
        for suite in suites:
            for case in suite:
                self.assertEqual(Scenario.from_record(asdict(case)), case)
                env = case.environment()
                schemas.add((env.observation_fields, tuple(central_features(env, env.get_global_state()))))
                _, report = play(env, "rule", 101)
                self.assertEqual(report["recovery_success"], case.impossible_reason is None)
                if case.impossible_reason:
                    self.assertIsNone(report["recovery_time_seconds"])
        self.assertEqual(len(schemas), 1)

    def test_greedy_execution_has_no_global_reads_until_metrics(self):
        env = make_learning_environment(reconstruct=True)
        network = AgentNetwork(len(env.observation_fields), 4, 2, 8)
        diagnostic = env.get_global_state

        def only_after_horizon(*args, **kwargs):
            state = diagnostic(*args, **kwargs)
            self.assertTrue(state["trajectory"][-1]["terminated"])
            return state

        with patch.object(env, "get_global_state", side_effect=only_after_horizon) as access:
            _, report = play(env, "qmix", 11, network=network, include_trace=True)
        self.assertEqual(access.call_count, 1)
        self.assertTrue(all(row["actions"]["R1"] == 0 for row in report["decisions"][:5]))
        self.assertIn("reconstructed", {event["kind"] for event in report["events"]})
        self.assertEqual(set(env.get_global_state()["snapshot"].instances), {"R1", "R2"})

    def test_fractional_completion_recovery_time_and_time_limit_frames(self):
        env = make_learning_environment(variant=LearningVariant(
            failure_time=.5, route_active=True,
            durations=Durations(relay_reassignment=1, service_configuration=.5),
        ))
        replay, report = play(env, "rule", 7, record=True, include_trace=True)
        self.assertEqual(report["recovery_time_seconds"], 2)
        self.assertTrue(replay.transitions[-1].truncated)
        self.assertFalse(replay.transitions[-1].terminal)
        self.assertTrue(all(step.elapsed == 1 for step in replay.transitions))
        self.assertEqual(len(replay.frames), len(replay.transitions) + 1)
