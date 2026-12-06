"""Day-1 gray-failure gate: fault semantics, baseline rules, retry causality, statistics."""

import unittest

from coheal.scenarios.correlated_resilience import (MESSAGE, evaluate_case,
    generate_system, manifest)
from coheal.scenarios.gray_failure_gate import (GATE_ARMS, GateSpec, _sign_test,
    gate_manifest, gray_faults, paired, run_gray_gate)


class GrayFailureGateTests(unittest.TestCase):
    def setUp(self):
        self.spec = GateSpec(sizes=(12,), development_per_cell=1, validation_per_cell=1,
                             include_stochastic=False, bootstrap_replicates=200)
        self.generator = self.spec.generator()
        self.system = generate_system(gate_manifest(self.spec)["development"][0], self.generator)
        self.faults = gray_faults(self.system, self.spec)

    def _fault(self, stratum, role, function):
        return next(fault for fault, details in self.faults if details["stratum"] == stratum
                    and details["target_role"] == role and details["function"] == function)

    def _run(self, fault, arm, delay=MESSAGE.delay):
        return evaluate_case(self.system, fault, arm, self.generator,
                             retry_detection_delay=delay)

    def test_manifest_has_no_held_out_split_and_new_identities(self):
        frozen = gate_manifest(self.spec)
        self.assertEqual(set(frozen), {"development", "validation"})
        old = {row["generator_seed"] for rows in manifest(self.generator.__class__()).values()
               for row in rows}
        self.assertFalse(old & {row["generator_seed"] for rows in frozen.values() for row in rows})

    def test_every_gray_fault_keeps_host_alive_and_disables_role(self):
        gray = [details for _, details in self.faults if details["stratum"].startswith("gray")]
        self.assertTrue(gray)
        for details in gray:
            self.assertTrue(details["host_alive"])
            self.assertFalse(details["role_operational"])
        crash = [details for _, details in self.faults if details["stratum"] == "host_crash"]
        self.assertEqual(len(crash), 2)
        self.assertTrue(all(not details["host_alive"] for details in crash))

    def test_noisy_background_is_reproducible_and_never_hits_target_host(self):
        again = gray_faults(self.system, self.spec)
        self.assertEqual(self.faults, again)
        for fault, details in self.faults:
            if details["stratum"] == "gray_noisy":
                host = self.system.state.instances[details["target_role"]].role.host
                self.assertNotIn(host, fault.failed_uavs)

    def test_liveness_keeps_gray_task_on_live_host_but_coheal_delegates(self):
        fault = self._fault("gray_pure", "R1", "compute")
        liveness = self._run(fault, "LIVENESS_ONLY")["outcome"]
        coheal = self._run(fault, "COHEAL_TWO")["outcome"]
        self.assertTrue(all(command.startswith("R1:") for command in liveness["selected_commands"]
                            if "restore_0" in command))
        self.assertTrue(any(command.startswith("delegate:restore_0:R2")
                            for command in coheal["selected_commands"]))
        self.assertLess(coheal["mission_loss"], liveness["mission_loss"])

    def test_liveness_reassigns_on_visible_host_crash(self):
        fault = self._fault("host_crash", "R1", "host")
        liveness = self._run(fault, "LIVENESS_ONLY")["outcome"]
        coheal = self._run(fault, "COHEAL_TWO")["outcome"]
        self.assertTrue(any(command.startswith("delegate:restore_0:R2")
                            for command in liveness["selected_commands"]))
        self.assertEqual(liveness["mission_loss"], coheal["mission_loss"])

    def test_retry_starts_only_after_delivered_rejection(self):
        fault = self._fault("gray_pure", "R1", "compute")
        for delay in (.5, 2.):
            outcome = self._run(fault, "LIVENESS_RETRY", delay)["outcome"]
            self.assertEqual(len(outcome["retries"]), 1)
            retry = outcome["retries"][0]
            self.assertEqual(retry["notified_roles"], ["R2"])
            starts = [event["time"] for event in outcome["events"]
                      if event["kind"] == "action_start"
                      and event["subject"] in retry["reassigned_commands"]]
            self.assertTrue(starts)
            self.assertGreaterEqual(min(starts), retry["rejected_at"] + delay)
            self.assertEqual(outcome["retry_notification_bytes"], 16)
        slow = self._run(fault, "LIVENESS_RETRY", 2.)["outcome"]["mission_loss"]
        fast = self._run(fault, "LIVENESS_RETRY", .5)["outcome"]["mission_loss"]
        self.assertGreater(slow, fast)

    def test_retry_is_inert_without_rejections(self):
        fault = self._fault("gray_pure", "R1", "compute")
        plain = self._run(fault, "COHEAL_TWO")["outcome"]
        retry = self._run(fault, "COHEAL_RETRY")["outcome"]
        self.assertEqual(retry["retries"], [])
        self.assertEqual(plain["mission_loss"], retry["mission_loss"])

    def test_all_gate_arms_share_hardware_cost(self):
        fault = self._fault("gray_pure", "R2", "energy")
        costs = {str(self._run(fault, arm)["cost"]) for arm in GATE_ARMS}
        self.assertEqual(len(costs), 1)

    def test_sign_test_and_paired_direction(self):
        self.assertAlmostEqual(_sign_test(5, 0), 0.0625)
        self.assertEqual(_sign_test(0, 0), None)
        rows = [{"system_id": f"s{i}", "fault_id": "f", "arm": arm, "mission_loss": loss,
                 "restored": True, "capped_delay": 1., "communication_bytes": 0}
                for i in range(6) for arm, loss in (("A", 1.), ("B", 2.))]
        result = paired(rows, "A", "B", "mission_loss", 200, 1)
        self.assertEqual(result["mean_difference"], -1.)
        self.assertEqual(result["system_wins_ties_losses"], [6, 0, 0])
        self.assertLess(result["ci95"][1], 0)

    def test_small_end_to_end_run_is_complete(self):
        report = run_gray_gate(self.spec)
        # one size x two families x (one development + one validation)
        systems = sum(len(rows) for rows in report["manifest"].values()) - len(report["excluded_systems"])
        self.assertEqual(systems, 4)
        per_system = len(self.faults)  # 12-UAV systems: 2 roles x (3 functions x 2 variants + 1 crash)
        self.assertEqual(len(report["rows"]), systems * per_system * len(GATE_ARMS))
        self.assertEqual(report["summary"]["diagnostics"]["gray_property_violations"], 0)
        self.assertIn(report["summary"]["gate"]["decision"], ("PASS", "FAIL"))
        self.assertEqual(len(report["freeze"]["manifest_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
