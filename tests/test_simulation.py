import unittest
from dataclasses import replace

from coheal.core.dependencies import RecoveryRole
from coheal.core.network import Link
from coheal.reconstruction.authority import AuthorityPermits
from coheal.scenarios.recovery_demo import make_recovery_case, run_recovery_demo
from coheal.simulation.actions import (
    ActivateRoute, Actor, Noop, ReassignTask, apply_action,
)
from coheal.simulation.search import ReachabilityStatus, search_recovery
from coheal.simulation.state import ActiveInstance


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.initial, self.reconstruct, self.relay, self.route = make_recovery_case()
        self.task_id = self.relay.task_id
        self.original = Actor("R1", "R1-original")

    def test_reconstruction_enables_relay_and_does_not_revive_d3(self):
        first = apply_action(self.initial, self.reconstruct)
        self.assertTrue(first.success)
        self.assertFalse(self.initial.service_up(self.task_id))
        self.assertFalse(first.state.service_up(self.task_id))
        self.assertEqual(first.state.task_feasibility(self.task_id).feasible, 1)
        self.assertEqual(self.initial.task_feasibility(self.task_id).feasible, 0)
        second = apply_action(first.state, self.relay)
        self.assertTrue(second.success)
        self.assertTrue(second.state.service_up(self.task_id))
        self.assertEqual(second.state.budgets["D5", "energy"], 1)
        self.assertEqual(first.state.budgets["D5", "energy"], 2)
        self.assertNotIn(self.route, self.initial.network.links)
        self.assertIn(self.route, second.state.network.links)
        self.assertEqual(second.state.permanently_failed, frozenset({"D3"}))
        self.assertFalse(second.state.network.is_operational("D3"))
        self.assertFalse(apply_action(second.state, self.relay).success)

    def test_state_defensively_copies_network_and_budgets(self):
        nodes = dict(self.initial.network.nodes)
        budgets = dict(self.initial.budgets)
        state = replace(self.initial, network=replace(self.initial.network, nodes=nodes), budgets=budgets)
        nodes.clear()
        budgets.clear()
        self.assertEqual(state.signature(), self.initial.signature())
        with self.assertRaises(TypeError):
            state.network.nodes["D3"] = state.network.nodes["D5"]
        with self.assertRaises(TypeError):
            state.budgets["D5", "energy"] = 0
        with self.assertRaises(ValueError):
            replace(state, budgets={("D5", "energy"): -1})

    def test_reconstruction_requires_both_seed_dependencies_and_permit(self):
        missing_grant = replace(self.initial, bootstrap_permits=AuthorityPermits())
        denied = apply_action(missing_grant, self.reconstruct)
        self.assertIs(denied.state, missing_grant)
        self.assertIn("bootstrap_authority_missing", {blocker.code for blocker in denied.event.blockers})
        unavailable = replace(self.initial, seeds={
            "S5": replace(self.initial.seeds["S5"], required_state_available=False),
        })
        denied = apply_action(unavailable, self.reconstruct)
        self.assertFalse(denied.success)
        self.assertIn("image_or_state_unavailable", {blocker.code for blocker in denied.event.blockers})

    def test_isolated_and_unauthorized_instances_cannot_command(self):
        original_relay = replace(self.relay, actor=self.original)
        isolated = apply_action(self.initial, original_relay)
        self.assertEqual(isolated.event.blockers[0].code, "actor_unavailable")
        state = apply_action(self.initial, self.reconstruct).state
        unauthorized = apply_action(replace(state, command_owners={}), self.relay)
        self.assertEqual(unauthorized.event.blockers[0].code, "command_authority_missing")

    def test_reconstruction_replaces_exclusive_logical_instance(self):
        state = apply_action(self.initial, self.reconstruct).state
        self.assertEqual(set(state.instances), {"R1"})
        self.assertEqual(dict(state.command_owners), {"R1": "R1-replacement"})
        self.assertEqual(state.instances["R1"].role.host, "D5")
        stale = apply_action(state, replace(self.relay, actor=self.original))
        self.assertEqual(stale.event.blockers[0].code, "inactive_instance")
        repeated = apply_action(state, self.reconstruct)
        self.assertEqual(repeated.event.blockers[0].code, "instance_identity_already_used")

    def test_route_cannot_fabricate_link_or_activate_dead_endpoint(self):
        state = apply_action(self.initial, self.reconstruct).state
        action = ActivateRoute("activate", self.relay.actor, "D5", (Link("D5", "D4"),))
        denied = apply_action(state, action)
        self.assertEqual(denied.event.blockers[0].code, "link_not_physically_modeled")
        dead_link = Link("D3", "D5")
        state = replace(state, physical_links=state.physical_links | {dead_link})
        denied = apply_action(state, replace(action, links=(dead_link,)))
        self.assertEqual(denied.event.blockers[0].code, "link_endpoint_unavailable")

    def test_insufficient_resource_or_capability_spends_nothing(self):
        state = apply_action(self.initial, self.reconstruct).state
        denied_state = replace(state, capabilities={"D5": frozenset()}, budgets={("D5", "energy"): 0})
        denied = apply_action(denied_state, self.relay)
        self.assertIs(denied.state, denied_state)
        self.assertEqual({blocker.code for blocker in denied.event.blockers},
                         {"relay_capability_missing", "relay_energy_insufficient"})

    def test_reassignment_requires_authorized_operational_receiver(self):
        state = apply_action(self.initial, self.reconstruct).state
        alternate = ActiveInstance(RecoveryRole("R2", "D1"), "R2-original")
        state = replace(state, instances={**state.instances, "R2": alternate})
        action = ReassignTask("transfer", self.relay.actor, self.task_id, "R2")
        denied = apply_action(state, action)
        self.assertEqual(denied.event.blockers[0].code, "command_authority_missing")
        state = replace(state, command_owners={**state.command_owners, "R2": "R2-original"})
        changed = apply_action(state, action)
        self.assertTrue(changed.success)
        self.assertEqual(state.services[self.task_id].task.responsible_role_ids, {"R1"})
        self.assertEqual(changed.state.services[self.task_id].task.responsible_role_ids, {"R2"})
        self.assertFalse(apply_action(changed.state, self.relay).success)
        delegated = replace(self.relay, actor=Actor("R2", "R2-original"))
        self.assertTrue(apply_action(changed.state, delegated).state.service_up(self.task_id))

    def test_shortest_witness_and_canonical_noop_deduplication(self):
        actions = (self.relay, Noop(), self.reconstruct)
        result = search_recovery(self.initial, actions)
        self.assertEqual(result.status, ReachabilityStatus.RECOVERABLE)
        self.assertEqual(result.gamma, 1)
        self.assertEqual(result.explored_states, 3)
        self.assertEqual(result.restored_tasks, {self.task_id})
        self.assertEqual([event.action_id for event in result.witness],
                         [self.reconstruct.action_id, self.relay.action_id])
        ordered = replace(self.initial, network=replace(
            self.initial.network, links=self.initial.network.links[::-1],
        ))
        self.assertEqual(ordered.signature(), self.initial.signature())
        self.assertEqual(search_recovery(ordered, actions[::-1]), result)

    def test_depth_state_and_unknown_bounds_remain_inconclusive(self):
        actions = (self.reconstruct, self.relay)
        depth = search_recovery(self.initial, actions, max_depth=1)
        count = search_recovery(self.initial, actions, max_states=1)
        unknown = search_recovery(replace(self.initial, budgets={}), actions)
        incomplete = search_recovery(self.initial, (), model_complete=False)
        for result, reason in ((depth, "depth_limit"), (count, "state_limit"),
                               (unknown, "unknown_evidence"), (incomplete, "incomplete_action_model")):
            with self.subTest(reason=reason):
                self.assertEqual(result.status, ReachabilityStatus.INCONCLUSIVE)
                self.assertIsNone(result.gamma)
                self.assertEqual(result.reasons, (reason,))

    def test_exhaustion_with_only_noop_proves_deadlock_of_finite_model(self):
        result = search_recovery(self.initial, (Noop(),), max_depth=0, max_states=1)
        self.assertEqual(result.status, ReachabilityStatus.DEADLOCK)
        self.assertEqual(result.gamma, 0)
        self.assertEqual(result.explored_states, 1)
        empty = search_recovery(self.initial, (), blocked_tasks=frozenset())
        self.assertEqual(empty.status, ReachabilityStatus.NO_BLOCKED_TASKS)
        self.assertIsNone(empty.gamma)

    def test_gamma_only_requires_one_member_of_the_initial_blocked_set(self):
        service = self.initial.services[self.task_id]
        second = replace(service, task=replace(service.task, task_id="unserved",
                                              candidate_actions=()))
        state = replace(self.initial, services={**self.initial.services, "unserved": second})
        result = search_recovery(state, (self.reconstruct, self.relay))
        self.assertEqual(result.blocked_tasks, {self.task_id, "unserved"})
        self.assertEqual(result.restored_tasks, {self.task_id})
        self.assertEqual(result.gamma, 1)

    def test_demo_alternative_and_isolated_seed(self):
        cases = run_recovery_demo()
        alternate = cases["alternative_without_reconstruction"]
        self.assertEqual(alternate["status"], "RECOVERABLE")
        self.assertEqual([event["action_type"] for event in alternate["witness"]],
                         ["ActivateRoute", "AssignRelay"])
        self.assertEqual(alternate["final_state"]["instances"]["R1"]["host"], "D4")
        isolated = cases["isolated_seed"]
        self.assertEqual(isolated["status"], "NO_BLOCKED_TASKS")
        self.assertFalse(isolated["final_state"]["seeds"]["S5"]["operational"])
        self.assertTrue(isolated["final_state"]["instances"]["R1"]["operational"])
        self.assertFalse(isolated["attempts"][0]["success"])
        self.assertEqual(cases["unreachable"]["status"], "DEADLOCK")
