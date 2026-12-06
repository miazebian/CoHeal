import unittest
from dataclasses import replace

from coheal.scenarios.mar_demo import run_mar_demo
from coheal.scenarios.placement_demo import make_placement_case
from coheal.simulation.failover import DeploymentBudget
from coheal.simulation.mar import ActiveAgentOption, deploy_agents, place_agents
from coheal.simulation.actions import Actor, apply_action
from coheal.core.dependencies import RecoveryRole, RequiredFunction, EntityRef, EntityKind, operationally_available


class MARTests(unittest.TestCase):
    def test_extra_agent_availability_and_shared_dependency(self):
        baseline, _, _, _, _ = make_placement_case()
        role = RecoveryRole("R3", "D2", required_functions=(RequiredFunction(
            "state", (EntityRef(EntityKind.INFRASTRUCTURE, "mission_state"),)),))
        self.assertTrue(operationally_available(role, baseline.network))
        self.assertFalse(operationally_available(role, replace(baseline.network, resources={
            **baseline.network.resources, "mission_state": replace(
                baseline.network.resources["mission_state"], operational=False)})))

    def test_frozen_placement_respects_each_budget(self):
        role = RecoveryRole("R3", "D2")
        option = ActiveAgentOption("R3", "D2", role, 4, 3000, 2, .2, 32, frozenset())
        self.assertEqual((), place_agents((option,), 1, DeploymentBudget(4, 2999, 2), {"R3": {"f"}}))
        self.assertEqual((option,), place_agents((option,), 1, DeploymentBudget(4, 3000, 2),
                                                 {"R3": {"f"}}))

    def test_extra_role_authority_and_replay(self):
        result = run_mar_demo()
        self.assertEqual(result, run_mar_demo())
        self.assertFalse(result["architectures"]["TWO_ACTIVE"]["cases"]["relay_down"]["mission_restored"])
        self.assertTrue(result["architectures"]["THREE_ACTIVE_DEPENDENCY_AWARE"]["cases"]["relay_down"]["mission_restored"])
        self.assertEqual(4, result["architectures"]["FOUR_ACTIVE"]["active_roles"])
        self.assertFalse(result["architectures"]["FOUR_ACTIVE"]["cases"]["shared_state_down"]["mission_restored"])

    def test_conflicting_instance_cannot_command(self):
        baseline, _, _, _, actions = make_placement_case()
        role = RecoveryRole("R3", "D2")
        option = ActiveAgentOption("R3", "D2", role, 4, 3000, 2, .2, 32, frozenset({"relay"}))
        deployed = deploy_agents(baseline, (option,))
        bad = replace(actions[0], actor=Actor("R3", "impostor"))
        self.assertFalse(apply_action(deployed, bad).success)
        self.assertEqual("inactive_instance", apply_action(deployed, bad).event.blockers[0].code)


if __name__ == "__main__":
    unittest.main()
