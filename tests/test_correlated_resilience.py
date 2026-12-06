"""Focused Phase 11A generated-system and comparison invariants."""

import unittest

from coheal.scenarios.correlated_resilience import (
    GeneratorSpec, _self_blocking, evaluate_case, generate_system, manifest,
    sample_fault, fit_placement_policy,
    audit_recovery_search,
)
from coheal.simulation.failures import FailureScenario
from coheal.simulation.delivered_observation import delivered_view, publish_local_reports
from coheal.simulation.messages import MessageBus, MessageSettings


class CorrelatedResilienceTests(unittest.TestCase):
    def setUp(self):
        self.spec = GeneratorSpec(development_per_cell=1, validation_per_cell=1,
                                  held_out_per_cell=1, faults_per_level=2)
        self.entries = manifest(self.spec)

    def test_splits_have_distinct_systems_and_graphs(self):
        systems = [generate_system(item, self.spec) for split in self.entries
                   for item in self.entries[split]]
        self.assertEqual(len(systems), len({item.system_id for item in systems}))
        self.assertEqual(len(systems), len({item.graph_digest for item in systems}))

    def test_all_sizes_have_feasible_directed_baseline_and_alternatives(self):
        for entry in self.entries["development"]:
            system = generate_system(entry, self.spec)
            self.assertIn(system.size, (12, 24, 48))
            self.assertTrue(all(system.state.service_up(task)
                                for task in system.state.services))
            self.assertTrue(system.actions)

    def test_shared_risk_motif_has_pre_fault_self_blocking_assignment(self):
        diverse, shared = (generate_system(item, self.spec)
                           for item in self.entries["development"][:2])
        self.assertEqual(_self_blocking(diverse), 0)
        self.assertGreater(_self_blocking(shared), 0)

    def test_correlated_draw_is_reproducible_and_marginal_rule_is_recorded(self):
        system = generate_system(self.entries["development"][1], self.spec)
        first = sample_fault(system, self.spec, 1., 0)
        self.assertEqual(first, sample_fault(system, self.spec, 1., 0))
        group = first[1]["group_draws"][0]
        components = set(group["components"])
        selected = set(first[1]["failed_components"])
        self.assertEqual(components <= selected, group["common_draw"])

    def test_fixed_hardware_and_cold_seed_timing_parity(self):
        system = generate_system(self.entries["development"][1], self.spec)
        fault = FailureScenario("hub", failed_uavs=frozenset({"U03"}),
                                failed_services=frozenset({"restore_0"}))
        simple = evaluate_case(system, fault, "SIMPLE_FAILOVER", self.spec)
        coheal = evaluate_case(system, fault, "COHEAL_TWO", self.spec)
        self.assertEqual(simple["cost"], coheal["cost"])
        seed = evaluate_case(system, fault, "COHEAL_SEED", self.spec)
        cold = evaluate_case(system, fault, "COHEAL_COLD", self.spec)
        self.assertEqual(seed["outcome"]["mission_loss"], cold["outcome"]["mission_loss"])
        self.assertEqual(seed["cost"], cold["cost"])

    def test_budget_infeasible_has_no_invented_outcome(self):
        system = generate_system(self.entries["development"][0], self.spec)
        fault, _ = sample_fault(system, self.spec, 0., 0)
        low = GeneratorSpec(development_per_cell=1, validation_per_cell=1,
                            held_out_per_cell=1, faults_per_level=2, cpu_cap=.01)
        result = evaluate_case(system, fault, "MAR_OPTIMIZED", low)
        self.assertFalse(result["feasible_budget"])
        self.assertIsNone(result["outcome"])

    def test_development_only_placement_is_deterministic(self):
        systems = [generate_system(item, self.spec)
                   for item in self.entries["development"]]
        self.assertEqual(fit_placement_policy(systems, self.spec),
                         fit_placement_policy(systems, self.spec))

    def test_scoped_report_delivery_does_not_expose_other_role(self):
        system = generate_system(self.entries["development"][0], self.spec)
        first = system.state.instances["R1"].role.host
        bus = MessageBus(MessageSettings(delay=.5, max_age=2))
        publish_local_reports(system.state, bus, 0, receivers=(first,))
        bus.advance(1, reachable=system.state.network.reachable)
        own = delivered_view(system.state, "R1", bus, 1)
        other = delivered_view(system.state, "R2", bus, 1)
        self.assertTrue(own.reporters)
        self.assertFalse(other.reporters)

    def test_bounded_search_keeps_structural_failures(self):
        small = GeneratorSpec(sizes=(12,), development_per_cell=1,
            validation_per_cell=1, held_out_per_cell=1, faults_per_level=2)
        result = audit_recovery_search(small)
        self.assertEqual(len(result["rows"]), 12)
        self.assertGreater(result["counts"]["STRUCTURALLY_UNRECOVERABLE"], 0)


if __name__ == "__main__":
    unittest.main()
