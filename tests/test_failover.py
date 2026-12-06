import unittest
from dataclasses import replace

from coheal.core.dependencies import EntityKind, EntityRef, RequiredFunction
from coheal.reconstruction.authority import AuthorityPermits
from coheal.scenarios.comparison_demo import run_comparison
from coheal.scenarios.placement_demo import make_placement_case
from coheal.simulation.actions import ActivateStandby, apply_action
from coheal.simulation.failover import DeploymentBudget, DeploymentOption, select_deployment
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.state import ActiveInstance
from coheal.simulation.timeline import (
    Durations, MissionService, StandbyCost, TimedCommand, TimedFailure, run_timeline,
)


class FailoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.comparison = run_comparison()
        cls.plans = cls.comparison["architectures"]

    def setUp(self):
        baseline, _, _, _, self.relays = make_placement_case()
        role = baseline.instances["R1"].role.on_host("D5")
        standby = ActiveInstance(replace(role, required_functions=role.required_functions + (
            RequiredFunction("local_state", (EntityRef(EntityKind.INFRASTRUCTURE, "seed_storage"),)),
        )), "W5")
        self.state = replace(baseline, standbys={"W5": standby})
        self.action = ActivateStandby("failover", "R1", "W5")
        self.fault = FailureScenario("relay_fault", failed_uavs=frozenset({"D3"}))

    def test_host_survival_does_not_imply_warm_readiness(self):
        failed = apply_failure(self.state, replace(self.fault, unavailable_resources=frozenset({"seed_storage"})))
        self.assertTrue(failed.network.is_operational("D5"))
        denied = apply_action(failed, self.action)
        self.assertFalse(denied.success)
        self.assertEqual(denied.event.blockers[0].code, "standby_dependencies_unavailable")
        self.assertIs(denied.state, failed)

    def test_requires_authority_and_replaces_one_logical_instance(self):
        failed = apply_failure(self.state, self.fault)
        denied = apply_action(replace(failed, bootstrap_permits=AuthorityPermits()), self.action)
        self.assertEqual(denied.event.blockers[0].code, "standby_authority_missing")
        activated = apply_action(failed, self.action)
        self.assertTrue(activated.success)
        self.assertEqual(set(activated.state.instances), {"R1"})
        self.assertEqual(dict(activated.state.command_owners), {"R1": "W5"})
        self.assertFalse(apply_action(activated.state, self.action).success)

    def test_failover_timing_and_interrupted_partial_cost(self):
        service = MissionService("relay", self.relays[0].task_id)
        command = (TimedCommand(3, self.action, communication_bytes=32, start_communication_bytes=8),)
        failure = TimedFailure(2, self.fault)
        def run(*extra):
            return run_timeline(self.state, (service,), command, (failure, *extra),
                                failure_time=2, horizon=8, critical_actions=self.relays,
                                durations=Durations(standby_failover=2))
        successful = run()
        event = next(event for event in successful.events if event.kind == "standby_failover")
        self.assertEqual(event.time, 5)
        self.assertEqual(successful.time_to_actionable_role, 3)
        self.assertIsNone(successful.time_to_full_mission)
        self.assertEqual(successful.runtime.failover_energy, 1)
        self.assertEqual(successful.runtime.bootstrap_energy, 0)
        self.assertEqual(successful.runtime.communication_bytes, 40)
        interrupted = run(TimedFailure(4, FailureScenario("grant_lost", revoke_bootstrap_authority=True)))
        self.assertEqual(interrupted.runtime.communication_bytes, 8)
        self.assertEqual(interrupted.runtime.failover_energy, 0)
        self.assertIn("action_interrupted", {event.kind for event in interrupted.events})

    def test_frozen_budgeted_random_deployment_is_reproducible(self):
        options = tuple(DeploymentOption(name, 2, StandbyCost(10, 2, 1)) for name in "abc")
        budget = DeploymentBudget(5, 20, 3)
        first = select_deployment(options, budget, {}, random_seed=7)
        self.assertEqual(first, select_deployment(options[::-1], budget, {}, random_seed=7))
        self.assertNotEqual(first, select_deployment(options, budget, {}, random_seed=1))
        self.assertEqual(len(first), 1)
        self.assertTrue(budget.permits(first))

    def test_comparison_pairs_fault_and_mission_conditions(self):
        design = {fault["scenario_id"] for fault in self.comparison["design"]}
        held = {fault["scenario_id"] for fault in self.comparison["held_out"]}
        self.assertFalse(design & held)
        for plan in self.plans.values():
            self.assertEqual(set(plan["cases"]), design | held)
        for name in design | held:
            timelines = [plan["cases"][name]["timeline"] for plan in self.plans.values()]
            reference = timelines[0]
            for timeline in timelines:
                self.assertEqual(timeline["failure_time"], reference["failure_time"])
                self.assertEqual(timeline["horizon"], reference["horizon"])
                self.assertEqual(timeline["services_available_at_failure"],
                                 reference["services_available_at_failure"])

    def test_both_architectures_win_different_synthetic_cases(self):
        warm = self.plans["CONVENTIONAL_WARM_STANDBY"]["cases"]
        seeds = self.plans["COHEAL_OPTIMIZED"]["cases"]
        none = self.plans["NO_BACKUP"]["cases"]
        self.assertEqual(warm["D3_destroyed"]["timeline"]["cumulative_mission_loss"], 3.75)
        self.assertEqual(seeds["D3_destroyed"]["timeline"]["cumulative_mission_loss"], 5.25)
        self.assertEqual(none["D3_destroyed"]["timeline"]["cumulative_mission_loss"], 7.5)
        self.assertIsNone(none["relay_configuration_lost"]["actionable_replacement_coverage"])
        self.assertEqual(none["relay_configuration_lost"]["timeline"]["time_to_full_mission"], 4)
        self.assertFalse(warm["warm_sync_loss"]["actionable_replacement_coverage"])
        self.assertTrue(seeds["warm_sync_loss"]["actionable_replacement_coverage"])
        for cases in (warm, seeds):
            self.assertIsNone(cases["partition_no_authority"]["timeline"]["time_to_full_mission"])
            self.assertFalse(cases["partition_no_authority"]["suspicion"]["proves_failure"])
            self.assertFalse(cases["beyond_capacity"]["actionable_replacement_coverage"])
        self.assertEqual(self.plans["COHEAL_OPTIMIZED"]["selected"], ("S2", "S5"))
        rows = self.comparison["sensitivity"]
        self.assertTrue(all(row["placement_cost"] <= row["budget"]["placement"] for row in rows))
        self.assertEqual(next(row for row in rows if row["architecture"] == "COST_MATCHED_STANDBY"
                              and row["budget"]["placement"] == 8)["selected"], ("W2", "W5"))
