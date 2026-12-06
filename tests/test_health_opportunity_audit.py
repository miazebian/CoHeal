import unittest

from coheal.scenarios.health_causal_experiment import cases
from coheal.scenarios.health_opportunity_audit import physical_headroom, replay_branch, replay_schedule


CONFIG = {"advertisements": {"delay": 1, "expires": 3, "size": 12, "drop_every": 0}}


class HealthOpportunityAuditTests(unittest.TestCase):
    def test_physical_search_finds_relay_witness(self):
        case = next(item for item in cases("held_out", 41) if item.name == "both_healthy")
        result = physical_headroom(case, CONFIG)
        self.assertEqual(result["status"], "RECOVERABLE")
        self.assertTrue(result["witness"])

    def test_branch_replays_same_prefix_and_checks_local_mask(self):
        case = next(item for item in cases("held_out", 41) if item.name == "both_healthy")
        decisions = [(0, 0)] * case.variant.horizon
        baseline = replay_branch(case, CONFIG, decisions)
        self.assertTrue(baseline["feasible"])
        denied = replay_branch(case, CONFIG, decisions, index=0, role="R1", action=2)
        self.assertFalse(denied["feasible"])
        accepted = replay_branch(case, CONFIG, decisions, index=2, role="R1", action=2)
        self.assertTrue(accepted["feasible"])
        self.assertLess(accepted["mission_loss"], baseline["mission_loss"])

    def test_timed_schedule_preserves_authority_and_mask(self):
        case = next(item for item in cases("held_out", 41) if item.name == "both_healthy")
        decisions = [(0, 0)] * case.variant.horizon
        denied = replay_schedule(case, CONFIG, decisions, {0: {"R1": 2}})
        self.assertFalse(denied["feasible"])
        accepted = replay_schedule(case, CONFIG, decisions, {2: {"R1": 2}})
        self.assertTrue(accepted["feasible"])
        self.assertTrue(accepted["restored"])

    def test_physical_witness_does_not_imply_delivered_feasibility(self):
        case = next(item for item in cases("held_out", 41) if item.name == "stale_telemetry")
        self.assertEqual(physical_headroom(case, CONFIG)["status"], "RECOVERABLE")
        decisions = [(0, 0)] * case.variant.horizon
        for tick in range(case.variant.horizon):
            self.assertFalse(replay_branch(case, CONFIG, decisions,
                index=tick, role="R1", action=2)["feasible"])

    def test_unauthorized_peer_cannot_receive_takeover_schedule(self):
        case = next(item for item in cases("held_out", 41)
                    if item.name == "no_authorized_alternative")
        result = replay_schedule(case, CONFIG, [(0, 0)] * case.variant.horizon,
                                 {3: {"R1": 3}, 6: {"R2": 2}})
        self.assertFalse(result["feasible"])


if __name__ == "__main__":
    unittest.main()
