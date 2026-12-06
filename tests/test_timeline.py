import unittest
from dataclasses import replace

from coheal.core.dependencies import RecoveryRole
from coheal.reconstruction.authority import AuthorityPermits
from coheal.scenarios.five_uav import make_five_uav_scenario
from coheal.scenarios.recovery_demo import make_recovery_case
from coheal.scenarios.timeline_demo import run_timeline_demo
from coheal.simulation.actions import Actor
from coheal.simulation.failures import FailureScenario
from coheal.simulation.state import ActiveInstance
from coheal.simulation.timeline import (
    Durations, MissionService, TimedCommand, TimedFailure, run_timeline,
)


class TimelineTests(unittest.TestCase):
    def setUp(self):
        baseline, bootstrap, self.relay, _ = make_recovery_case()
        network = make_five_uav_scenario().network
        self.state = replace(baseline, network=network, permanently_failed=frozenset())
        self.bootstrap = replace(bootstrap, energy_cost=1)
        self.services = (
            MissionService("communications", self.relay.task_id, weight=3),
            MissionService("storage", required_resources=("mission_state",)),
        )
        self.failure = TimedFailure(2, FailureScenario("D3_down", failed_uavs=frozenset({"D3"})))
        self.script = (TimedCommand(2, self.bootstrap, 120), TimedCommand(5, self.relay, 30))

    def run_case(self, script=None, extra=(), horizon=10, state=None, durations=Durations()):
        return run_timeline(
            self.state if state is None else state, self.services,
            self.script if script is None else script, (self.failure, *extra),
            failure_time=2, horizon=horizon, critical_actions=(self.relay,), durations=durations,
        )

    def test_exact_loss_and_separate_restoration_times(self):
        result = self.run_case()
        self.assertEqual(result.cumulative_mission_loss, 4.5)
        self.assertEqual(result.time_to_actionable_role, 3)
        self.assertEqual(result.time_to_service, {"communications": 6, "storage": 0})
        self.assertEqual(result.time_to_full_mission, 6)
        self.assertEqual([(point.time, point.mission_availability) for point in result.samples],
                         [(0, 1), (2, .25), (5, .25), (8, 1), (12, 1)])
        self.assertEqual(result.runtime.bootstrap_energy, 1)
        self.assertEqual(result.runtime.execution_energy, 1)
        self.assertEqual(result.runtime.communication_bytes, 150)
        self.assertIn(("D5", "energy", 0), result.final_budgets)
        self.assertEqual(self.state.budgets["D5", "energy"], 2)

    def test_completion_precedes_same_time_start_and_prevents_overlap(self):
        extra_start = TimedCommand(3, replace(self.bootstrap, action_id="busy", instance_id="other"))
        result = self.run_case(script=(*self.script, extra_start))
        self.assertEqual([event.kind for event in result.events if event.time == 5],
                         ["reconstruction", "action_start"])
        self.assertEqual(next(event for event in result.events if event.subject == "busy").blockers[0].code,
                         "role_busy")

    def test_fault_at_completion_interrupts_and_charges_nothing(self):
        fault = TimedFailure(5, FailureScenario("lost_grant", revoke_bootstrap_authority=True))
        result = self.run_case(extra=(fault,))
        self.assertEqual([event.kind for event in result.events if event.time == 5],
                         ["failure", "action_interrupted", "action_start_rejected"])
        self.assertIsNone(result.time_to_actionable_role)
        self.assertEqual(result.cumulative_mission_loss, 7.5)
        self.assertEqual(result.runtime.bootstrap_energy, 0)
        self.assertEqual(result.runtime.communication_bytes, 0)

    def test_link_loss_interrupts_inflight_relay(self):
        fault = TimedFailure(6, FailureScenario("link_failed",
                                               failed_links=frozenset({("D4", "D5")})))
        result = self.run_case(extra=(fault,))
        event = next(event for event in result.events if event.kind == "action_interrupted")
        self.assertIn("link_not_physically_modeled", {item.code for item in event.blockers})
        self.assertIsNone(result.time_to_full_mission)
        self.assertEqual(result.runtime.execution_energy, 0)
        self.assertEqual(result.runtime.bootstrap_energy, 1)

    def test_second_completion_rechecks_shared_budget(self):
        incumbent = self.state.instances["R1"]
        service = self.state.services[self.relay.task_id]
        candidate = replace(service.task.candidate_actions[0], critical_task_id="second")
        second = replace(service, task=replace(service.task, task_id="second",
                         responsible_role_ids=frozenset({"R2"}), candidate_actions=(candidate,)))
        state = replace(
            self.state, budgets={("D5", "energy"): 1},
            instances={
                "R1": replace(incumbent, role=incumbent.role.on_host("D5")),
                "R2": ActiveInstance(RecoveryRole("R2", "D5"), "R2-original"),
            },
            command_owners={**self.state.command_owners, "R2": "R2-original"},
            services={**self.state.services, "second": second},
        )
        first = replace(self.relay, actor=Actor("R1", incumbent.instance_id))
        other = replace(self.relay, actor=Actor("R2", "R2-original"), action_id="second",
                        task_id="second")
        result = self.run_case(state=state, script=(TimedCommand(2, first), TimedCommand(2, other)))
        completions = [event for event in result.events if event.kind == "action_completion"]
        self.assertEqual(len(completions), 2)
        self.assertFalse(completions[0].blockers)
        self.assertEqual(completions[1].blockers[0].code, "relay_energy_insufficient")
        self.assertEqual(result.runtime.execution_energy, 1)

    def test_unfinished_at_horizon_does_not_apply_action_effect(self):
        result = self.run_case(horizon=4)
        self.assertEqual(result.cumulative_mission_loss, 3)
        self.assertEqual(result.unresolved_services, ("communications",))
        self.assertIsNone(result.time_to_service["communications"])
        self.assertEqual(result.events[-2].kind, "action_unfinished")

    def test_storage_dependency_and_exact_integration_through_later_failure(self):
        fault = TimedFailure(9, FailureScenario("storage_down",
                                               unavailable_resources=frozenset({"mission_state"})))
        result = self.run_case(extra=(fault,))
        self.assertEqual(result.cumulative_mission_loss, 5.25)
        self.assertTrue(result.services_available_at_horizon["communications"])
        self.assertFalse(result.services_available_at_horizon["storage"])

    def test_no_authority_or_isolated_actor_is_rejected(self):
        state = replace(self.state, bootstrap_permits=AuthorityPermits())
        isolated = replace(self.relay, actor=Actor("R1", "R1-original"))
        result = self.run_case(state=state, script=(TimedCommand(2, self.bootstrap),
                                                  TimedCommand(3, isolated)))
        self.assertEqual([event.blockers[-1].code for event in result.events if event.blockers],
                         ["bootstrap_authority_missing", "actor_unavailable"])

    def test_configured_timing_and_matched_demo_repeatability(self):
        result = self.run_case(durations=Durations(relay_reassignment=1, service_configuration=1))
        self.assertEqual(result.time_to_full_mission, 5)
        demo = run_timeline_demo()
        self.assertEqual(demo, run_timeline_demo())
        self.assertEqual([case["cumulative_mission_loss"] for case in demo["cases"].values()],
                         [2.25, 7.5, 4.5])
