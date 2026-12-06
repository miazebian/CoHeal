import unittest
from dataclasses import replace
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Install the qmix extra for PyTorch tests") from None

from coheal.learning.qmix import QMIX, QMIXConfig, td_targets, unroll
from coheal.learning.qmix_networks import AgentNetwork, LocalController, MonotonicMixer, masked_argmax
from coheal.learning.qmix_runner import evaluate, play, train
from coheal.learning.replay import Episode, EpisodeReplay, Frame, Transition, collate
from coheal.scenarios.learning_demo import make_learning_environment


class QMIXTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.frame = Frame(((1., 0., 1.), (0., 0., 0.)), (.2, .3, .4, .5, .1),
                           ((True, True, False, False), (True, False, False, False)), (True, True))
        self.long = Episode((self.frame, replace(self.frame, resets=(False, False)),
                             replace(self.frame, resets=(True, False))),
                            (Transition((1, 0), 1, 1), Transition((0, 0), .5, 2, truncated=True)))
        self.short = Episode((self.frame, self.frame), (Transition((0, 0), 1., 1, terminal=True),))

    def test_tensor_shapes_and_monotonic_mixer(self):
        agent = AgentNetwork(3, 4, 2, 8, previous_action=False)
        q, memory = agent(torch.zeros(6, 2, 3), torch.zeros(6, 2, dtype=torch.long),
                          torch.tensor([[0, 1]]).expand(6, 2), torch.zeros(6, 2, 8))
        self.assertEqual(q.shape, (6, 2, 4))
        self.assertEqual(memory.shape, (6, 2, 8))
        mixer = MonotonicMixer(5, 2, 7, 9)
        utilities = torch.randn(3, 4, 2, requires_grad=True)
        state = torch.randn(3, 4, 5)
        first, second = mixer.weights(state)
        self.assertEqual(first.shape, (3, 4, 2, 7))
        self.assertEqual(second.shape, (3, 4, 7, 1))
        joint = mixer(utilities, state)
        self.assertEqual(joint.shape, (3, 4))
        self.assertTrue((first >= 0).all() and (second >= 0).all())
        self.assertTrue((torch.autograd.grad(joint.sum(), utilities)[0] >= -1e-7).all())

    def test_decentralized_masking_and_noop(self):
        env = make_learning_environment()
        observation = env.get_observations()["R1"]
        mask = env.get_available_actions()["R1"]
        agent = AgentNetwork(len(observation), 4, 2, 8)
        controller = LocalController(agent, 0, 3)
        self.assertEqual(mask, (True, False, False, False))
        self.assertTrue(all(controller.select(observation, mask, epsilon) == 0
                            for epsilon in (0, 1) for _ in range(8)))
        self.assertEqual(masked_argmax(torch.tensor([[1., 100.]]),
                                       torch.tensor([[True, False]])).item(), 0)

    def test_double_q_selects_online_legal_action_and_evaluates_target(self):
        batch = collate((self.short,))
        learner = QMIX(3, 5, 4, 2, QMIXConfig())
        with torch.no_grad():
            learner.target_agent.output.weight.zero_()
            learner.target_agent.output.bias.copy_(torch.tensor([10., 3., 20., 30.]))
        online = torch.tensor([[[[1., 2., 200., 100.], [1., 2., 200., 100.]]] * 2])
        next_joint = learner.next_joint_values(batch, online)
        expected = learner.target_mixer(torch.tensor([[[3., 10.]]]), batch.states[:, 1:])
        torch.testing.assert_close(next_joint, expected)

    def test_elapsed_discount_terminal_and_truncation(self):
        batch = collate((self.short, self.long))
        targets = td_targets(batch, torch.full((2, 2), 4.), .5, 1)
        self.assertEqual(targets[0, 0].item(), 1)
        self.assertEqual(targets[1, 0].item(), 3)
        self.assertEqual(targets[1, 1].item(), 1.5)
        self.assertTrue(batch.truncations[1, 1] and not batch.terminals[1, 1])

    def test_replay_padding_does_not_contribute_to_loss(self):
        replay = EpisodeReplay(2, 11)
        for episode in (self.short, self.long):
            replay.append(episode)
        self.assertEqual(replay.sample(2).valid.sum().item(), 3)
        batch = collate((self.short, self.long))
        self.assertEqual(batch.observations.shape, (2, 3, 2, 3))
        self.assertFalse(batch.valid[0, 1])
        self.assertEqual(batch.masks[0, 2, 0].tolist(), [True, False, False, False])
        learner = QMIX(3, 5, 4, 2, QMIXConfig())
        torch.manual_seed(7)
        other = QMIX(3, 5, 4, 2, QMIXConfig())
        changed = replace(batch, rewards=batch.rewards.masked_fill(~batch.valid, 100000))
        self.assertAlmostEqual(learner.train_batch(batch), other.train_batch(changed), places=6)

    def test_gradients_target_update_and_deterministic_learning_sanity(self):
        learner = QMIX(3, 5, 4, 2, QMIXConfig(gamma=0, target_interval=2, learning_rate=.01))
        batch = collate((self.long, self.short))
        initial = learner.train_batch(batch)
        for module in (learner.agent, learner.mixer):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        for online, target in ((learner.agent, learner.target_agent), (learner.mixer, learner.target_mixer)):
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(online.parameters(), target.parameters())))
        learner.train_batch(batch)
        for online, target in ((learner.agent, learner.target_agent), (learner.mixer, learner.target_mixer)):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(online.parameters(), target.parameters())))
        losses = [learner.train_batch(batch) for _ in range(24)]
        self.assertTrue(all(map(isfinite, losses)))
        self.assertLess(losses[-1], initial * .5)

    def test_recurrent_reset_and_global_state_isolation(self):
        agent = AgentNetwork(3, 4, 2, 8)
        batch = collate((self.long,))
        changed = batch.observations.clone()
        changed[:, :2] += 7
        other = replace(batch, observations=changed, states=batch.states + 100)
        original_q, other_q = unroll(agent, batch), unroll(agent, other)
        torch.testing.assert_close(original_q[:, 2, 0], other_q[:, 2, 0])
        torch.testing.assert_close(original_q, unroll(agent, replace(batch, states=batch.states + 100)))
        first, second = LocalController(agent, 0, 7), LocalController(agent, 0, 7)
        for controller, candidate in ((first, batch), (second, replace(batch, states=batch.states + 100))):
            controller.restore_instance("R1")
            _, history = agent(candidate.observations[:, 0, 0], torch.tensor([-1]),
                               torch.tensor([0]), controller.memory)
            controller.restore_instance("R1-next", history, previous=0)
        self.assertEqual(first.select(self.frame.observations[0], self.frame.masks[0]),
                         second.select(self.frame.observations[0], self.frame.masks[0]))

    def test_checkpoint_evaluation_and_role_reconstruction_replay(self):
        _, report = play(make_learning_environment(), "rule", 7)
        self.assertEqual(report["mission_loss"], 3)
        replay, _ = play(make_learning_environment(reconstruct=True), "rule", 7, record=True)
        self.assertEqual(replay.frames[5].resets, (True, False))
        self.assertTrue(replay.transitions[-1].truncated)
        self.assertFalse(replay.transitions[-1].terminal)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            report = train(path, 2, 7, QMIXConfig(batch_size=2))
            self.assertEqual(report["updates"], 1)
            first = evaluate(path / "model.pt", 101)
            self.assertEqual(first, evaluate(path / "model.pt", 101))
            self.assertTrue(all(case["qmix"]["invalid_actions"] == 0
                                for case in first["scenarios"].values()))
