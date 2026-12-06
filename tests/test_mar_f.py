"""MAR-F transport and architecture parity regression checks."""

import unittest
from dataclasses import replace

from coheal.scenarios.architecture_demo import _case, _provision, _setup
from coheal.simulation.actions import Reconstruct
from coheal.simulation.delivered_observation import delivered_view, publish_local_reports
from coheal.simulation.failures import apply_failure
from coheal.simulation.messages import MessageBus, MessageSettings
from coheal.simulation.mar import mar_script
from coheal.simulation.timeline import ActivationStages, TimedCommand, TimedFailure, run_timeline


class DeliveredInformationTests(unittest.TestCase):
    def setUp(self):
        self.base, self.options, self.actions, self.services, self.design, self.held = _setup()

    def test_no_delivery_means_unknown_task_and_no_command(self):
        failed = apply_failure(self.base, self.design[0])
        bus = MessageBus(MessageSettings(delay=1, max_age=2))
        publish_local_reports(failed, bus, 2)
        view = delivered_view(self.base, "R1", bus, 2.5)
        self.assertNotIn(next(iter(self.base.services)), view.task_status)
        self.assertEqual((), mar_script(self.base,
            tuple(action for action in self.actions if action.actor.role_id == "R1"),
            start=2.5, delivered_views={"R1": view}))

    def test_partition_and_staleness_hide_remote_status(self):
        failed = apply_failure(self.base, self.design[0])
        bus = MessageBus(MessageSettings(delay=.5, max_age=1))
        publish_local_reports(failed, bus, 2)
        bus.advance(2.5, reachable=failed.network.reachable)
        view = delivered_view(self.base, "R1", bus, 2.5)
        self.assertNotIn("D3", view.reporters)
        self.assertNotIn("D3", view.projected.capabilities)
        stale = delivered_view(self.base, "R1", bus, 3.1)
        self.assertEqual(frozenset(), stale.reporters)

    def test_undelivered_remote_budget_cannot_change_local_view(self):
        option = next(item for item in self.options if item.name == "R3")
        initial = _provision(self.base, (option,))
        failed = apply_failure(initial, self.design[0])
        changed = replace(failed, budgets={**failed.budgets, ("D5", "energy"): 0})
        views = []
        for state in (failed, changed):
            bus = MessageBus(MessageSettings(delay=.5, max_age=2))
            publish_local_reports(state, bus, 2)
            bus.advance(2.5, reachable=lambda source, target:
                source != "D5" and state.network.reachable(source, target))
            views.append(delivered_view(initial, "R3", bus, 2.5))
        self.assertEqual(views[0], views[1])
        self.assertNotIn(("D5", "energy"), views[0].projected.budgets)

    def test_seed_and_flexible_cold_match_on_same_host(self):
        options = {item.name: item for item in self.options}
        for fault in (*self.design, *self.held):
            with self.subTest(fault=fault.scenario_id):
                seed = _case(self.base, (options["S2"],), fault, self.actions, self.services)
                cold = _case(self.base, (options["C2"],), fault, self.actions, self.services)
                self.assertEqual(seed["mission_loss"], cold["mission_loss"])
                self.assertEqual(seed["mission_restored"], cold["mission_restored"])
                self.assertEqual(seed["bootstrap_time"], cold["bootstrap_time"])
                self.assertEqual(seed["runtime"]["communication_bytes"],
                                 cold["runtime"]["communication_bytes"])
                self.assertEqual(sum(seed["runtime"][key] for key in
                    ("bootstrap_energy", "execution_energy", "failover_energy")),
                    sum(cold["runtime"][key] for key in
                    ("bootstrap_energy", "execution_energy", "failover_energy")))

    def test_remote_transfer_time_and_incomplete_horizon(self):
        local = ActivationStages("D2", "D2", 4096, 4096)
        remote = ActivationStages("D2", "D5", 4096, 4096)
        self.assertEqual(0, local.transfer)
        self.assertEqual(1, remote.transfer)
        self.assertEqual(local.first_action_time + 1, remote.first_action_time)
        option = next(item for item in self.options if item.name == "S2")
        state = _provision(self.base, (option,))
        action = Reconstruct("partial", "S2", "R1", "D5", "new", 1)
        result = run_timeline(state, self.services, (TimedCommand(.1, action),),
            (TimedFailure(0, self.design[1]),), failure_time=0, horizon=.7,
            activation_stages={"partial": remote})
        self.assertTrue(any(event.kind == "transfer_incomplete" for event in result.events))
        self.assertGreater(result.runtime.communication_bytes, 0)
        self.assertLess(result.runtime.communication_bytes, remote.artifact_bytes)

    def test_local_and_remote_reconstruction_timeline(self):
        option = next(item for item in self.options if item.name == "S2")
        state = _provision(self.base, (option,))
        observed = {}
        for host in ("D2", "D5"):
            action = Reconstruct("timed", "S2", "R1", host, "replacement", 1)
            plan = ActivationStages("D2", host, 4096, 4096)
            result = run_timeline(state, self.services, (TimedCommand(.1, action),),
                (TimedFailure(0, self.design[1]),), failure_time=0, horizon=5,
                activation_stages={"timed": plan})
            completion = next(event.time for event in result.events if event.kind == "reconstruction")
            observed[host] = completion, result.runtime.communication_bytes
        self.assertAlmostEqual(observed["D5"][0] - observed["D2"][0], 1)
        self.assertEqual(observed["D5"][1] - observed["D2"][1], 4096)


if __name__ == "__main__":
    unittest.main()
