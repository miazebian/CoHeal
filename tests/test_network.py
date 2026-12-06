import unittest

from coheal.core.network import Link, NetworkSnapshot, UAV
from coheal.scenarios.five_uav import make_five_uav_scenario


class NetworkTests(unittest.TestCase):
    def test_directed_links_are_not_implicitly_bidirectional(self):
        n = NetworkSnapshot({"A": UAV("A"), "B": UAV("B")}, (Link("A", "B"),))
        self.assertTrue(n.reachable("A", "B"))
        self.assertFalse(n.reachable("B", "A"))

    def test_relay_failure_breaks_dependent_route(self):
        s = make_five_uav_scenario()
        self.assertTrue(s.network.reachable("D4", "D1"))
        self.assertFalse(s.network.fail("D3").reachable("D4", "D1"))
        self.assertTrue(s.network.fail("D3").reachable("D5", "D1"))

    def test_down_endpoints_are_not_reachable(self):
        s = make_five_uav_scenario()
        self.assertFalse(s.network.fail("D5").reachable("D5", "D5"))

    def test_link_thresholds(self):
        n = NetworkSnapshot({"A": UAV("A"), "B": UAV("B")},
                            (Link("A", "B", delivery_ratio=0.5),))
        self.assertFalse(n.reachable("A", "B"))

    def test_failure_returns_new_snapshot(self):
        s = make_five_uav_scenario()
        failed = s.network.fail("D3")
        self.assertTrue(s.network.is_operational("D3"))
        self.assertFalse(failed.is_operational("D3"))


if __name__ == "__main__":
    unittest.main()
