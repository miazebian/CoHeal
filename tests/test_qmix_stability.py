import unittest
from dataclasses import asdict, replace

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Install the qmix extra for stability tests") from None

from coheal.learning.qmix import QMIX, QMIXConfig, unroll
from coheal.learning.qmix_stability import configurations, regressions, select_checkpoint
from coheal.learning.replay import Episode, EpisodeReplay, Frame, Transition, collate


class QMIXStabilityTests(unittest.TestCase):
    def test_presets_change_only_the_intended_factors(self):
        primary, factors = configurations()
        baseline = asdict(primary["CURRENT_COHEAL"])
        self.assertEqual(QMIXConfig(**baseline), QMIXConfig())
        self.assertEqual(primary, configurations()[0])
        for key, field in (("soft_targets", "target_tau"), ("mse", "loss"),
                           ("multiplicative_epsilon", "epsilon_decay"),
                           ("lower_learning_rate", "learning_rate")):
            self.assertEqual({name for name, val in asdict(factors[key]).items() if val != baseline[name]}, {field})
        self.assertEqual(QMIXConfig(**{"agent_hidden": 16}).loss, "huber")

    def test_polyak_update_and_epsilon(self):
        learner = QMIX(2, 3, 4, 2, QMIXConfig(target_tau=.05, epsilon_decay=.996))
        before = [parameter.detach().clone() for parameter in learner.target_mixer.parameters()]
        with torch.no_grad():
            for parameter in learner.mixer.parameters():
                parameter.add_(2)
        learner.updates = 1
        learner.update_targets()
        self.assertEqual(learner.last_target_update, "soft")
        for initial, current in zip(before, learner.target_mixer.parameters()):
            torch.testing.assert_close(current, initial + .1)
        self.assertEqual(learner.config.epsilon(0), 1)
        self.assertAlmostEqual(learner.config.epsilon(300), .996 ** 300)
        self.assertEqual(learner.config.epsilon(1200), .05)

    def test_mse_finite_gradients_with_padded_recurrent_replay(self):
        torch.manual_seed(7)
        mask = ((True, False, False, False), (True, True, False, False))
        frame = Frame(((0., 1.), (1., 0.)), (1., 0., 1.), mask, (True, True))
        later = replace(frame, resets=(False, True))
        short = Episode((frame, later), (Transition((0, 1), 1, 1, terminal=True),), "short")
        long = Episode((frame, later, later), (Transition((0, 1), 1, 1),
                       Transition((0, 0), -1, .5, truncated=True)), "long")
        replay = EpisodeReplay(2, 7)
        replay.append(short)
        replay.append(long)
        batch = replay.sample(2)
        self.assertCountEqual(replay.last_sample_labels, ("short", "long"))
        self.assertEqual(batch.valid.sum().item(), 3)
        learner = QMIX(2, 3, 4, 2, QMIXConfig(loss="mse", target_tau=.05))
        self.assertTrue(torch.isfinite(torch.tensor(learner.train_batch(batch))))
        self.assertGreater(learner.last_gradient_norm, 0)
        outputs = unroll(learner.agent, collate((long,)))
        torch.testing.assert_close(outputs[:, 1, 1], outputs[:, 2, 1])

    def test_validation_selection_and_regression_use_distinct_criteria(self):
        rows = [
            {"episode": 64, "validation_successes": 1, "validation_loss": 5,
             "held_out": 0, "probes": {"case": {"recovery_success": True}}},
            {"episode": 128, "validation_successes": 1, "validation_loss": 5,
             "held_out": 10, "probes": {"case": {"recovery_success": False}}},
            {"episode": 256, "validation_successes": 0, "validation_loss": 1,
             "held_out": 20, "probes": {"case": {"recovery_success": False}}},
        ]
        self.assertEqual(select_checkpoint(rows)["episode"], 64)
        self.assertEqual(regressions(rows), [{"probe": "case", "from": 64, "to": 128}])
