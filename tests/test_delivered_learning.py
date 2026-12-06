"""Delivered telemetry and acknowledgement information boundary."""

import unittest

from coheal.scenarios.learning_demo import LearningVariant, make_learning_environment
from coheal.simulation.messages import MessageSettings


class DeliveredLearningTests(unittest.TestCase):
    def make(self, settings=MessageSettings(delay=.5, max_age=2)):
        return make_learning_environment(
            variant=LearningVariant(route_active=True, assignments=("R1", "R2")),
            resource_aware=True, telemetry=settings)

    def test_no_packet_before_delivery_and_later_local_mask(self):
        env = self.make()
        self.assertEqual(-1, env.get_observations()["R1"][0])
        task = next(i for i, name in enumerate(env.observation_fields)
                    if name.startswith("task:") and name.endswith(":up"))
        self.assertEqual(-1, env.get_observations()["R1"][task])
        self.assertEqual((True, False, False, False), env.get_available_actions()["R1"])
        env.step({"R1": 0, "R2": 0})
        self.assertEqual(1, env.get_observations()["R1"][0])
        self.assertTrue(env.get_available_actions()["R1"][2])

    def test_remote_state_stays_unknown_when_all_packets_drop(self):
        env = self.make(MessageSettings(delay=.5, max_age=2, drop_every=1))
        task = next(i for i, name in enumerate(env.observation_fields)
                    if name.startswith("task:") and name.endswith(":up"))
        for _ in range(3):
            env.step({"R1": 0, "R2": 0})
            self.assertEqual(-1, env.get_observations()["R1"][task])

    def test_dropped_reports_cannot_change_local_actions(self):
        env = self.make(MessageSettings(delay=.5, max_age=2, drop_every=1))
        for _ in range(3):
            self.assertEqual((True, False, False, False), env.get_available_actions()["R1"])
            env.step({"R1": 0, "R2": 0})
        self.assertEqual(-1, env.get_observations()["R1"][0])

    def test_acknowledgement_arrives_after_delay_and_is_sanitized(self):
        env = self.make()
        env.step({"R1": 0, "R2": 0})
        env.step({"R1": 2, "R2": 0})
        self.assertEqual((), env.get_local_acknowledgements("R1"))
        env.step({"R1": 0, "R2": 0})
        env.step({"R1": 0, "R2": 0})
        self.assertEqual((), env.get_local_acknowledgements("R1"))
        env.step({"R1": 0, "R2": 0})
        ack, = env.get_local_acknowledgements("R1")
        self.assertEqual(("completed", "R1_relay"), (ack["kind"], ack["action"]))
        self.assertEqual(4.5, ack["received"])
        self.assertNotIn("mission_availability", ack)
        self.assertNotIn("blockers", ack)
        self.assertEqual((), env.get_local_acknowledgements("R1"))


if __name__ == "__main__":
    unittest.main()
