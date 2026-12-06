import unittest
from dataclasses import replace

from coheal.core.dependencies import EntityKind, EntityRef, RecoveryRole
from coheal.core.feasibility import (
    CheckStatus, Factor, FeasibilityEvidence, RecoveryAction, RecoveryTask,
    ResourceRequirement, actionable, evaluate_action, evaluate_task,
)
from coheal.core.network import Link
from coheal.reconstruction.authority import AuthorityPermits
from coheal.reconstruction.evaluate import evaluate_reconstruction
from coheal.scenarios.five_uav import make_five_uav_scenario


class FeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.scenario = make_five_uav_scenario()
        self.network = self.scenario.network
        self.role = self.scenario.role
        self.target = EntityRef(EntityKind.UAV, "D3")
        self.action = RecoveryAction(
            "repair", "restore", "D1",
            required_capabilities=("diagnostics",),
            requires_physical_access=True,
            required_resources=(ResourceRequirement("energy", 4),),
            prerequisites=("maintenance_window",),
        )
        self.task = RecoveryTask("restore", self.target, (self.action,), frozenset({"R1"}))
        self.evidence = FeasibilityEvidence(
            capabilities={"R1": frozenset({"diagnostics"})},
            resources={("R1", "energy"): 4},
            physical_access={("R1", self.target): True},
            prerequisites={("restore", "maintenance_window"): True},
        )

    def test_every_factor_can_be_satisfied(self):
        result = evaluate_action(self.role, self.action, self.network,
                                 task=self.task, evidence=self.evidence)
        self.assertEqual(result.feasible, 1)
        self.assertEqual({check.factor for check in result.checks}, set(Factor))
        self.assertEqual(result.blockers, ())

    def test_operational_agent_reports_all_task_blockers(self):
        action = replace(self.action, command_target="D2")
        evidence = FeasibilityEvidence(
            capabilities={"R1": frozenset()},
            resources={("R1", "energy"): 3},
            physical_access={("R1", self.target): False},
            prerequisites={("restore", "maintenance_window"): False},
        )
        result = evaluate_action(self.role, action, self.network.fail("D2"),
                                 task=self.task, evidence=evidence)
        self.assertEqual(result.feasible, 0)
        self.assertEqual(result.checks[0].status, CheckStatus.SATISFIED)
        self.assertEqual([check.factor for check in result.blockers], [
            Factor.CAPABILITY, Factor.ACCESS, Factor.ACCESS, Factor.RESOURCE, Factor.PREREQUISITE,
        ])
        self.assertEqual({check.status for check in result.blockers}, {CheckStatus.CONFIRMED_UNSATISFIED})

    def test_unreported_remote_status_and_missing_evidence_are_unknown(self):
        evidence = FeasibilityEvidence(observer="D5")
        result = evaluate_action(self.role, self.action, self.network.fail("D3"),
                                 task=self.task, evidence=evidence)
        self.assertEqual(result.feasible, 0)
        self.assertEqual({check.factor for check in result.blockers}, set(Factor))
        self.assertEqual({check.status for check in result.blockers}, {CheckStatus.UNKNOWN})

    def test_observer_mode_requires_separate_directed_communication_evidence(self):
        evidence = replace(self.evidence, observer="D5",
                           communication_access={("D1", "D4"): True})
        result = evaluate_action(self.role, self.action, self.network,
                                 task=self.task, evidence=evidence)
        self.assertEqual([(item.factor, item.status) for item in result.blockers],
                         [(Factor.ACCESS, CheckStatus.UNKNOWN)])
        evidence = replace(evidence, communication_access={("D4", "D1"): True})
        self.assertTrue(actionable(self.role, self.action, self.network,
                                   task=self.task, evidence=evidence))

    def test_empty_actions_and_no_roles_have_zero_feasibility(self):
        task = replace(self.task, candidate_actions=())
        other = RecoveryRole("R2", "D5")
        result = evaluate_task(task, (self.role, other), self.network)
        self.assertEqual(result.feasible, 0)
        self.assertEqual([pair.feasible for pair in result.assignments], [0, 0])
        self.assertEqual([pair.infeasible_assignment for pair in result.assignments], [1, 0])
        self.assertEqual(evaluate_task(self.task, (), self.network).feasible, 0)

    def test_d3_failure_blocks_r1_assignment_and_alternate_route_restores_feasibility(self):
        task = self.scenario.relay_recovery_task
        network = self.network.fail("D3")
        blocked = evaluate_task(task, (self.role,), network)
        self.assertTrue(network.is_operational("D4"))
        self.assertEqual(blocked.feasible, 0)
        self.assertEqual(blocked.assignments[0].infeasible_assignment, 1)
        self.assertEqual([check.factor for check in blocked.assignments[0].actions[0].blockers],
                         [Factor.OPERATIONAL, Factor.ACCESS])
        alternate = replace(network, links=network.links + (Link("D4", "D5"),))
        result = evaluate_task(task, (self.role,), alternate)
        self.assertEqual(result.feasible, 1)
        self.assertEqual(result.assignments[0].infeasible_assignment, 0)

    def test_maxima_include_alternative_actions_and_unassigned_roles(self):
        relay = self.scenario.relay_recovery_task
        blocked_action = replace(relay.candidate_actions[0], action_id="unavailable",
                                 command_target="D3")
        relay = replace(relay, candidate_actions=(blocked_action,) + relay.candidate_actions)
        result = evaluate_task(relay, (self.role, RecoveryRole("R2", "D5")), self.network.fail("D3"))
        self.assertEqual(result.feasible, 1)
        self.assertEqual([pair.infeasible_assignment for pair in result.assignments], [1, 0])
        self.assertEqual([action.feasible for action in result.assignments[1].actions], [0, 1])

    def test_reconstruction_can_supply_typed_task_and_evidence(self):
        result = evaluate_reconstruction(
            self.network.fail("D3"), self.scenario.seed, "D5", self.role,
            (self.action,), AuthorityPermits(frozenset({("R1", "D5")})),
            evidence=self.evidence, tasks={self.task.task_id: self.task},
        )
        self.assertTrue(result.actionable_reconstruction)
