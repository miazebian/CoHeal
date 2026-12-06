import unittest

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Install the qmix extra for diagnostics") from None

from coheal.learning.qmix import QMIXConfig
from coheal.learning.qmix_diagnostics import _learner, audit_batch, fixed_cases, fixed_run, one_step_outcomes, representation_probe
from coheal.learning.qmix_runner import play
from coheal.scenarios.learning_demo import make_learning_environment
from coheal.simulation.failures import FailureScenario
from coheal.simulation.timeline import TimedFailure


class QMIXDiagnosticsTests(unittest.TestCase):
    def test_real_one_step_outcomes_and_gradient_update(self):
        case = fixed_cases()["one_step"]
        outcomes = one_step_outcomes(case)
        self.assertGreater(outcomes["ASSIGN_RELAY"]["reward"], outcomes["NOOP"]["reward"])
        result = fixed_run(case, 7, 64, 64, 0)
        self.assertGreater(result["agent_delta_l2"], 0)
        self.assertGreater(result["mixer_delta_l2"], 0)
        self.assertTrue(result["probes"][-1]["greedy"]["recovery_success"])
        final = result["probes"][-1]["replay_audit"][0]
        self.assertTrue(final["terminal"])
        self.assertFalse(final["truncated"])
        self.assertEqual(final["td_target"], final["reward"])

    def test_delayed_completion_aligned_with_later_noop(self):
        env = fixed_cases()["cooperative"].environment(resource_aware=True)
        replay, report = play(env, "rule", 7, record=True, include_trace=True)
        relay_step = next(i for i, step in enumerate(replay.transitions) if step.actions[0] == 2)
        complete_step = next(i for i, row in enumerate(report["decisions"])
                             if row["reward_components"]["restoration"] > 0)
        self.assertEqual((relay_step, complete_step), (1, 3))
        self.assertEqual(replay.transitions[complete_step].actions, (0, 0))
        self.assertEqual(replay.frames[complete_step].observations,
                         tuple(report["decisions"][complete_step]["local_observations"].values()))
        self.assertEqual(replay.transitions[complete_step].reward, report["decisions"][complete_step]["step_reward"])
        self.assertTrue(replay.transitions[-1].truncated)
        self.assertTrue(all(step.elapsed == 1 for step in replay.transitions))
        learner = _learner(env, 7, QMIXConfig(gamma=.5))
        rows = audit_batch(learner, replay)
        for row in rows:
            self.assertAlmostEqual(row["td_target"], row["reward"] + .5 * row["next_target_mix"], places=6)

    def test_invalidated_delayed_command_remains_in_replay(self):
        env = make_learning_environment(additional_failures=(TimedFailure(
            2, FailureScenario("D5_down", failed_uavs=frozenset({"D5"})),
        ),))
        replay, report = play(env, "rule", 7, record=True, include_trace=True)
        self.assertEqual(replay.transitions[1].actions[0], 2)
        self.assertEqual(replay.transitions[3].actions, (0, 0))
        self.assertEqual(report["decisions"][3]["reward_components"]["rejection"], -.5)
        self.assertEqual(report["decisions"][3]["reward_components"]["restoration"], 0)

    def test_delayed_representation_and_resource_counterfactual(self):
        report = representation_probe(fixed_cases()["scarce"])
        self.assertTrue(report["histories"]["aware_delayed"][1]["indistinguishable"]["R2"])
        self.assertFalse(report["histories"]["aware_delayed"][2]["indistinguishable"]["R2"])
        self.assertTrue(all(row["indistinguishable"]["R2"] for row in report["histories"]["aware_all_dropped"]))
        self.assertFalse(report["witnesses"]["paid"]["R1"]["restored"])
        self.assertTrue(report["witnesses"]["paid"]["R2"]["restored"])
        self.assertLess(report["witnesses"]["free"]["R1"]["mission_loss"],
                        report["witnesses"]["free"]["R2"]["mission_loss"])
