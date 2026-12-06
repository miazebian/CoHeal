import unittest
from dataclasses import replace

from coheal.core.dependencies import operationally_available
from coheal.reconstruction.authority import AuthorityPermits
from coheal.reconstruction.evaluate import RecoverySeed, evaluate_reconstruction
from coheal.scenarios.five_uav import make_five_uav_scenario


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.scenario = make_five_uav_scenario()
        self.network = self.scenario.network.fail("D3")
        self.grant = AuthorityPermits(frozenset({("R1", "D5")}))

    def evaluate(self, seed=None, network=None, authority=None, host="D5"):
        return evaluate_reconstruction(
            network if network is not None else self.network,
            seed if seed is not None else self.scenario.seed,
            host,
            self.scenario.role,
            self.scenario.critical_actions,
            authority if authority is not None else self.grant,
        )

    def test_agent_isolated_even_when_host_survives(self):
        self.assertTrue(self.scenario.network.is_operational("D4"))
        self.assertFalse(operationally_available(self.scenario.role, self.network))
        self.assertTrue(self.network.is_operational("D4"))

    def test_seed_can_achieve_conditional_actionability(self):
        r = self.evaluate()
        self.assertTrue(r.bootstrap_feasible)
        self.assertTrue(r.actionable_reconstruction)

    def test_missing_authority_blocks_activation(self):
        r = self.evaluate(authority=AuthorityPermits())
        self.assertTrue(r.seed_ready)
        self.assertTrue(r.bootstrap_route)
        self.assertTrue(r.software_and_state)
        self.assertFalse(r.bootstrap_feasible)
        self.assertFalse(r.actionable_reconstruction)

    def test_seed_failure_blocks_reconstruction(self):
        r = self.evaluate(network=self.network.fail("D5"))
        self.assertFalse(r.seed_ready)
        self.assertFalse(r.actionable_reconstruction)

    def test_missing_policy_image_blocks_reconstruction(self):
        r = self.evaluate(seed=RecoverySeed("D5", policy_image_available=False))
        self.assertFalse(r.software_and_state)
        self.assertFalse(r.actionable_reconstruction)

    def test_replacement_host_missing_critical_path(self):
        # D4 is alive but cannot reach D1 after D3 failure.
        r = self.evaluate(host="D4", authority=AuthorityPermits(frozenset({("R1", "D4")})))
        self.assertFalse(r.bootstrap_route)
        self.assertFalse(r.replacement_operational)
        self.assertFalse(r.actionable_reconstruction)

    def test_seed_partition_does_not_imply_original_agent_failed(self):
        # All D5 links are removed, but R1 on D4 remains operational via D3.
        original = self.scenario.network
        isolated_seed_network = replace(
            original,
            links=tuple(link for link in original.links
                        if link.source != "D5" and link.target != "D5"),
        )
        self.assertTrue(operationally_available(self.scenario.role, isolated_seed_network))
        candidate = self.evaluate(network=isolated_seed_network)
        self.assertTrue(candidate.seed_ready)
        self.assertFalse(candidate.seed_operational)
        self.assertFalse(candidate.replacement_operational)
        self.assertFalse(candidate.actionable_reconstruction)
        # This test does not implement heartbeat suspicion or distributed consensus.

    def test_unknown_host_fails_closed(self):
        candidate = self.evaluate(host="D99")
        self.assertFalse(candidate.replacement_host_available)
        self.assertFalse(candidate.actionable_reconstruction)

    def test_no_critical_action_not_counted_as_ars(self):
        r = evaluate_reconstruction(self.network, self.scenario.seed, "D5", self.scenario.role,
                                    (), self.grant)
        self.assertFalse(r.critical_action_feasible)
        self.assertFalse(r.actionable_reconstruction)


if __name__ == "__main__":
    unittest.main()
