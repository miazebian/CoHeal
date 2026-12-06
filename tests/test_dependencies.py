import unittest
from dataclasses import replace

from coheal.cli import run_demo
from coheal.core.dependencies import (
    EntityKind, EntityRef, Relationship, RecoveryRole, RequiredFunction,
    observe_operational_availability, operationally_available,
)
from coheal.core.network import Link
from coheal.reconstruction.authority import AuthorityPermits
from coheal.reconstruction.evaluate import evaluate_reconstruction
from coheal.scenarios.five_uav import make_five_uav_scenario


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.scenario = make_five_uav_scenario()
        self.network = self.scenario.network

    def test_typed_relationships_and_informational_edges(self):
        role = replace(self.scenario.role, recovery_targets=("unavailable_target",))
        seed = replace(self.scenario.seed, bootstrap_roles=("unavailable_agent",))
        self.assertEqual(role.entity.kind, EntityKind.RECOVERY_AGENT)
        self.assertEqual(seed.entity.kind, EntityKind.RECOVERY_SEED)
        self.assertEqual({edge.relationship for edge in role.relationships + seed.relationships},
                         set(Relationship))
        self.assertTrue(operationally_available(role, self.network))
        self.assertTrue(operationally_available(seed, self.network))

    def test_and_over_functions_or_over_reachable_alternatives(self):
        role = RecoveryRole("test", "D4", required_functions=(
            RequiredFunction("command", (EntityRef(EntityKind.UAV, "D1"),
                                         EntityRef(EntityKind.UAV, "D2"))),
            RequiredFunction("state", (EntityRef(EntityKind.INFRASTRUCTURE, "mission_state"),)),
        ))
        network = replace(
            self.network,
            links=tuple(link for link in self.network.links if link != Link("D3", "D1")),
            resources={
                "mission_state": replace(self.network.resources["mission_state"], host="D4"),
            },
        )
        self.assertFalse(network.reachable("D4", "D1"))
        self.assertTrue(operationally_available(role, network))
        self.assertFalse(operationally_available(role, network.fail("D2")))
        self.assertFalse(operationally_available(role, replace(network, resources={})))
        self.assertFalse(operationally_available(role, network.fail("D4")))

    def test_empty_function_has_no_feasible_alternative(self):
        role = RecoveryRole("test", "D4", required_functions=(RequiredFunction("empty", ()),))
        self.assertFalse(operationally_available(role, self.network))

    def test_unreachable_status_is_unknown_and_reports_are_directed(self):
        role = self.scenario.role
        network = replace(self.network, links=(Link("D5", "D4"),))
        self.assertFalse(operationally_available(role, network))
        self.assertIsNone(observe_operational_availability("D5", role, network))
        network = replace(network, links=(Link("D4", "D5"),))
        self.assertIs(observe_operational_availability("D5", role, network), False)

    def test_five_uav_availability_matrix(self):
        self.assertEqual(run_demo()["availability"], {
            "Normal operation": {"R1": True, "S5": True},
            "D3 down": {"R1": False, "S5": True},
            "D3 down with alternate route": {"R1": True, "S5": True},
            "S5 partitioned": {"R1": True, "S5": False},
            "Shared mission-state resource down": {"R1": False, "S5": False},
        })

    def test_reconstruction_checks_seed_dependencies_host_capability_and_authority(self):
        network = self.network.fail("D3")
        permits = AuthorityPermits(frozenset({("R1", "D1")}))

        def evaluate(snapshot, authority=None):
            return evaluate_reconstruction(snapshot, self.scenario.seed, "D1",
                                           self.scenario.role, self.scenario.critical_actions,
                                           authority)

        self.assertTrue(evaluate(network, permits).actionable_reconstruction)
        unauthorized = evaluate(network)
        self.assertTrue(unauthorized.technical_bootstrap_feasible)
        self.assertFalse(unauthorized.bootstrap_feasible)
        incapable = replace(network, nodes={
            **network.nodes, "D1": replace(network.nodes["D1"], can_host_recovery=False),
        })
        self.assertFalse(evaluate(incapable, permits).replacement_host_available)
        self.assertFalse(evaluate(incapable, permits).technical_bootstrap_feasible)
        missing_storage = replace(network, resources={"mission_state": network.resources["mission_state"]})
        result = evaluate(missing_storage, permits)
        self.assertTrue(result.seed_ready)
        self.assertFalse(result.seed_operational)
        self.assertTrue(result.replacement_operational)
        self.assertFalse(result.actionable_reconstruction)


class ReplacementRoleTests(unittest.TestCase):
    """Paper Eq. 18: a replacement uses the NEW host's own compute/power."""

    def setUp(self):
        from coheal.core.dependencies import (EntityKind, EntityRef, RecoveryRole,
                                              RequiredFunction)
        from coheal.core.network import InfrastructureResource, NetworkSnapshot, UAV
        nodes = {name: UAV(name) for name in ("A", "B", "HUB", "STORE")}
        links = tuple(Link(s, t) for s in nodes for t in nodes if s != t)
        resources = {name: InfrastructureResource(name, host) for name, host in (
            ("compute:A", "A"), ("power:A", "A"), ("compute:B", "B"),
            ("mission_state", "STORE"))}
        self.network = NetworkSnapshot(nodes, links, resources=resources)
        infra = lambda name: EntityRef(EntityKind.INFRASTRUCTURE, name)
        self.role = RecoveryRole("R1", "A", required_functions=(
            RequiredFunction("command_channel", (EntityRef(EntityKind.UAV, "HUB"),)),
            RequiredFunction("compute", (infra("compute:A"),)),
            RequiredFunction("energy", (infra("power:A"),)),
            RequiredFunction("state", (infra("mission_state"),))))

    def _targets(self, role):
        return {function.name: [item.identifier for item in function.alternatives]
                for function in role.required_functions}

    def test_host_local_resources_move_and_others_stay(self):
        from coheal.core.dependencies import replacement_role
        moved = replacement_role(self.role, "B", self.network)
        targets = self._targets(moved)
        self.assertEqual(moved.host, "B")
        self.assertEqual(targets["compute"], ["compute:B"])
        self.assertEqual(targets["command_channel"], ["HUB"])    # communication kept
        self.assertEqual(targets["state"], ["mission_state"])    # remote infrastructure kept
        # B has no power resource: binding kept, so the replacement is honestly unavailable.
        self.assertEqual(targets["energy"], ["power:A"])

    def test_original_role_is_not_mutated(self):
        from coheal.core.dependencies import replacement_role
        replacement_role(self.role, "B", self.network)
        self.assertEqual(self._targets(self.role)["compute"], ["compute:A"])
