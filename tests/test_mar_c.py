import unittest

from coheal.scenarios.architecture_demo import run_architecture_comparison
from coheal.simulation.messages import Message, MessageBus, MessageSettings


class MARCValidationTests(unittest.TestCase):
    def test_parallel_roles_reduce_three_task_makespan(self):
        arms = run_architecture_comparison()["budgets"][-1]["architectures"]
        three = arms["MAR_THREE_OPTIMIZED"]["cases"]["multi_parallel"]
        four = arms["MAR_FOUR"]["cases"]["multi_parallel"]
        self.assertEqual((three["recovered_tasks"], four["recovered_tasks"]), (2, 3))
        self.assertEqual(four["recovery_makespan"], three["recovery_makespan"])
        starts = [event for event in four["events"] if event["kind"] == "action_start"]
        self.assertLess(len({event["time"] for event in starts}), len(starts))
        self.assertTrue(any("R4" in action for action in four["selected_actions"]))

    def test_shared_prerequisite_and_resource_contention(self):
        arm = run_architecture_comparison()["budgets"][-1]["architectures"]["MAR_FOUR"]
        self.assertFalse(arm["cases"]["multi_shared_prerequisite"]["mission_restored"])
        self.assertGreater(len(arm["cases"]["multi_energy_contention"]["unresolved_tasks"]), 0)

    def test_delayed_lost_and_stale_evidence_remains_unknown(self):
        bus = MessageBus(MessageSettings(delay=2, max_age=3, drop_every=2))
        first = Message("D4", "D2", "heartbeat", False, 1, 1, 8)
        second = Message("D4", "D2", "status", True, 1, 2, 8)
        self.assertTrue(bus.send(first, link_available=True))
        self.assertFalse(bus.send(second, link_available=True))
        bus.advance(2, reachable=lambda source, target: True)
        self.assertIsNone(bus.observe("D2", "D4", "heartbeat", 2))
        self.assertTrue(bus.suspect("D2", "D4", 2))
        bus.advance(3, reachable=lambda source, target: True)
        self.assertIs(bus.observe("D2", "D4", "heartbeat", 3), False)
        self.assertIsNone(bus.observe("D2", "D4", "heartbeat", 5))
        self.assertEqual(bus.delivered_bytes, 8)

    def test_partition_drops_in_flight_message(self):
        bus = MessageBus(MessageSettings(delay=1))
        bus.send(Message("D4", "D2", "status", True, 0, 1, 12), link_available=True)
        bus.advance(1, reachable=lambda source, target: False)
        self.assertIsNone(bus.observe("D2", "D4", "status", 1))
        self.assertEqual(bus.delivered_bytes, 0)


if __name__ == "__main__":
    unittest.main()
