"""Step 3b: stabilisation machinery (Part B), C1 scenario variants, C2 architecture test."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

from coheal.learning.environment import ROLES
from coheal.learning.gdrr_policy import (PPO, CentralController, HierarchicalPolicy, controller_status)
from coheal.scenarios import stabilisation as st
from coheal.scenarios.gdrr_baseline import _episode, manifest_hash
from coheal.scenarios.learned_baselines import BaselineSpec, options, suites
from coheal.scenarios.learning_demo import C1Variant, LearningVariant, make_learning_environment

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def _c1(family, split="development_eval"):
    spec = st.make_spec("c1", "R")
    return next(c for c in st.suite_splits("c1", spec)[split] if c.name.endswith(family))


class VariantTests(unittest.TestCase):
    def test_default_c1_variant_reproduces_learning_variant(self):
        base = LearningVariant(route_active=True, assignments=("R1",), horizon=14)
        sub = C1Variant(route_active=True, assignments=("R1",), horizon=14)
        envs = [make_learning_environment(variant=v, reconstruct=True) for v in (base, sub)]
        for env in envs:
            env.reset()
        for _ in range(14):
            obs = [env.get_observations() for env in envs]
            self.assertEqual(obs[0], obs[1])
            for env in envs:
                env.step({role: 0 for role in ROLES})
        self.assertEqual(*(env.get_global_state()["mission_loss"] for env in envs))

    def test_existing_step2_manifest_hash_is_unchanged(self):
        freeze = ARTIFACTS / "learned-R" / "freeze.json"
        if not freeze.exists():
            self.skipTest("learned-R artifacts not present")
        raw = json.loads((ARTIFACTS / "learned-R" / "spec.json").read_text())
        spec = BaselineSpec(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
        self.assertEqual(manifest_hash(spec, suites(spec)), json.loads(freeze.read_text())["manifest_sha256"])

    def test_c1_family_proportions(self):
        cases = st.c1_split("train", 24, 20261129)
        counts = Counter(c.name.split("-", 2)[-1] for c in cases)
        self.assertEqual(counts, {"r1_lost": 8, "r2_lost": 4, "gray_cooperation": 6, "agent_working": 3,
                                  "structural_block": 3})

    def test_r2_lost_has_no_seed_and_r1_lost_honours_seed_delay(self):
        env = _c1("r2_lost").environment(**options("dependency", st.make_spec("c1", "R"), None))
        env.reset()
        state = env.get_global_state(include_history=False)
        self.assertFalse(state["snapshot"].instances["R2"].role.enabled)
        self.assertEqual(state["remaining_seed_attempts"], ())
        case = _c1("r1_lost")
        env = case.environment(**options("dependency", st.make_spec("c1", "R"), None))
        env.reset()
        self.assertEqual(env.get_global_state(include_history=False)["remaining_seed_attempts"][0].time,
                         case.variant.seed_delay)


class PlacementTests(unittest.TestCase):
    def test_replicated_fails_over_after_one_second(self):
        env = _c1("r1_lost").environment(**options("liveness", st.make_spec("c1", "R"), "GDRR_REPLICATED"))
        env.reset()
        controller = CentralController(HierarchicalPolicy(len(env.observation_fields)), "replicated")
        self.assertFalse(controller.status(env)[0])          # t=0: R1's process lost, no failover yet
        env.step({role: 0 for role in ROLES})
        alive, reach = controller.status(env)                 # t=1: R2's replica took over
        self.assertTrue(alive)
        self.assertEqual((controller.active, controller.failovers), ("R2", 1))

    def test_protected_is_alive_but_reach_limited(self):
        env = _c1("r1_lost").environment(**options("liveness", st.make_spec("c1", "R"), "GDRR_PROTECTED_TL"))
        env.reset()
        self.assertTrue(controller_status(env, "protected")[0])
        self.assertEqual(controller_status(env, "immortal"), (True, (True, True)))


class SelectionAndStatsTests(unittest.TestCase):
    def test_worst_family_rule_beats_overall_average(self):
        good_avg_bad_gray = {"episode": 100, "worst_family_loss": 6.7, "validation_loss": 3.0}
        balanced = {"episode": 900, "worst_family_loss": 3.5, "validation_loss": 3.4}
        best = ((6.7, 3.0, 100), 100, None)
        self.assertTrue(st._better(balanced, best))
        self.assertFalse(st._better(good_avg_bad_gray, ((3.5, 3.4, 900), 900, None)))

    def test_collapse_respects_rule_and_unseen_exclusion(self):
        rule = {"gray_cooperation": {"recovered": 4, "n": 4}, "agent_working": {"recovered": 2, "n": 2},
                "structural_partial": {"recovered": 1, "n": 2}}
        arm = {"gray_cooperation": {"recovered": 1, "n": 4}, "agent_working": {"recovered": 2, "n": 2},
               "structural_partial": {"recovered": 0, "n": 2}}
        self.assertEqual(st.collapsed(arm, rule), ["gray_cooperation"])
        self.assertEqual(st.collapsed(arm, rule, ("gray_cooperation",)), [])

    def test_two_level_bootstrap_of_identical_arms_is_zero(self):
        data = {seed: {f"c{i}": {"mission_loss": float(i + seed)} for i in range(5)} for seed in (1, 2, 3)}
        # Seeds are resampled independently per arm, so even identical arms get a non-degenerate CI ...
        self.assertNotEqual(st.two_level_bootstrap(data, data, [f"c{i}" for i in range(5)], "mission_loss", 200, 3),
                            [0.0, 0.0])
        # ... and a single-seed arm against itself is exactly zero.
        same = {1: data[1]}
        self.assertEqual(st.two_level_bootstrap(same, same, [f"c{i}" for i in range(5)], "mission_loss", 200, 3),
                         [0.0, 0.0])
        self.assertIsNone(st.t_interval([1.0]))

    def test_stabilised_ppo_counts_minibatch_updates(self):
        env = _c1("gray_cooperation").environment(**options("liveness", st.make_spec("c1", "R"), "GDRR_IMMORTAL"))
        torch.manual_seed(2)
        config = st.PPO_CONFIGS["P3"]
        network = HierarchicalPolicy(len(env.observation_fields), config)
        controller = CentralController(network, "immortal", sample=True, generator=torch.Generator().manual_seed(2))
        batch = sum((_episode(env, controller, config) for _ in range(3)), [])
        learner = PPO(network, config, generator=torch.Generator().manual_seed(3))
        learner.update(batch, progress=.5)
        self.assertTrue(all(torch.isfinite(p).all() for p in network.parameters()))
        self.assertGreaterEqual(learner.updates, config.minibatches)
        self.assertEqual(learner.optimizer.param_groups[0]["lr"], config.learning_rate * .5)

    @staticmethod
    def _old_split(order, minibatches):
        """The pre-fix split, kept here only as the reference for the equivalence test."""
        size = max(1, len(order) // minibatches)
        return [order[start:start + size] for start in range(0, len(order), size)]

    def _ppo_update(self, name, split=None):
        from unittest import mock
        config = st.PPO_CONFIGS[name]
        env = _c1("gray_cooperation").environment(**options("liveness", st.make_spec("c1", "R"), "GDRR_IMMORTAL"))
        torch.manual_seed(2)
        network = HierarchicalPolicy(len(env.observation_fields), config)
        controller = CentralController(network, "immortal", sample=True, generator=torch.Generator().manual_seed(2))
        batch = sum((_episode(env, controller, config) for _ in range(4)), [])
        batch = batch[:4 * (len(batch) // 4) - 2]          # length = 2 mod 4: the case that exposed the bug
        learner = PPO(network, config, generator=torch.Generator().manual_seed(3))
        if split is None:
            learner.update(batch, progress=.5)
        else:
            with mock.patch("coheal.learning.gdrr_policy.minibatch_indices", split):
                learner.update(batch, progress=.5)
        return learner, network, len(batch)

    def test_minibatch_fix_leaves_p0_p1_p2_updates_and_weights_unchanged(self):
        for name in ("P0", "P1", "P2"):
            new, new_net, _ = self._ppo_update(name)
            old, old_net, _ = self._ppo_update(name, split=self._old_split)
            self.assertEqual((new.updates, new.samples, new.early_stops), (old.updates, old.samples, old.early_stops),
                             name)
            for (key, a), b in zip(new_net.state_dict().items(), old_net.state_dict().values()):
                self.assertTrue(torch.equal(a, b), f"{name} {key}")

    def test_p3_uses_exactly_four_balanced_minibatches(self):
        from coheal.learning.gdrr_policy import minibatch_indices
        parts = minibatch_indices(torch.arange(518), 4)
        self.assertEqual([len(p) for p in parts], [130, 130, 129, 129])
        self.assertEqual(sorted(torch.cat(parts).tolist()), list(range(518)))
        self.assertEqual(len(self._old_split(torch.arange(518), 4)), 5)          # the bug: a 2-sample 5th part
        self.assertEqual([len(p) for p in minibatch_indices(torch.arange(3), 4)], [1, 1, 1])
        self.assertTrue(torch.equal(minibatch_indices(torch.arange(7), 1)[0], self._old_split(torch.arange(7), 1)[0]))
        learner, _, size = self._ppo_update("P3")
        self.assertEqual(learner.updates % 4, 0)
        self.assertEqual(learner.samples, size * learner.updates // 4)
        old, _, _ = self._ppo_update("P3", split=self._old_split)
        self.assertEqual(old.updates % 5, 0)

    def test_stage2_seed_stats_rule_level_and_placement_note(self):
        stats = st.seed_stats({7: 3.844, 19: 4.312, 31: 4.0, 43: 5.0}, 3.844)
        self.assertEqual((stats["within"], stats["n"]), (2, 4))           # 3.844 and 4.0 <= 4.144
        self.assertAlmostEqual(stats["median"], 4.156)
        self.assertEqual(st.seed_stats({1: 3.5}, 3.844)["within"], 1)                     # beating the rule counts
        self.assertEqual(st.worst_family({"a": {"loss": 2.6}, "b": {"loss": 3.8}}), ("b", 3.8))
        arm = lambda vals: {"worst_family": {"validation_selected_checkpoint": st.seed_stats(vals, 3.844),
                                             "development": st.seed_stats(vals, 3.844)}}
        report = {"rule_level": {"validation": {"family": "seed_coordination", "loss": 3.844},
                                 "development": {"family": "seed_coordination", "loss": 3.844}, "within": .3},
                  "arms": {"COHEAL_QMIX": arm({7: 3.844}), "GDRR_ON_R1": arm({7: 5.44})}}
        text = "\n".join(st._level_section(report))
        self.assertIn("not** a proven best attainable level", text)
        self.assertIn("| COHEAL_QMIX | 7:3.84 | 3.844 | 1/1 |", text)
        self.assertIn("GDRR_ON_R1 has 0 seeds within: this follows from its placement", text)
        self.assertIn("possibly under-trained at this budget; P1-P3 collapsed to a fixed policy",
                      st.ARM_LABELS["GDRR_ON_R1"])

    def test_stage2_observation_audit_matches_diagnostic(self):
        spec = st.make_spec("base", "R")
        case = st.suite_splits("base", spec)["validation"][0]
        audit = st.observation_audit(spec, case, ["QMIX", "MATRA_ADAPTED", "COHEAL_QMIX", "GDRR_ON_R1"])
        self.assertTrue(audit["identical_fields"])
        got = {a: (v["operational"], v["mask"], v["network"]) for a, v in audit["arms"].items()}
        self.assertEqual(got, {"QMIX": ("liveness", "none", "GRU"), "MATRA_ADAPTED": ("liveness", "liveness", "DAN"),
                               "COHEAL_QMIX": ("dependency", "dependency", "GRU"),
                               "GDRR_ON_R1": ("liveness", "liveness", "hierarchical PPO")})
        text = "\n".join(st._observation_section({"observations": audit}))
        self.assertIn("\"no prerequisite edges, masking kept\" ablation", text)
        self.assertIn("not a single-factor ablation", text)
        self.assertIn("No arm has a compute-status field", text)

    def test_units_resume_and_stage1_needs_complete_runs(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            st.run_units(root, "base", "R", ["COHEAL_QMIX"], ["Q0"], [7], episodes=4)
            path = st.unit_path(root, "base", "R", "COHEAL_QMIX", "Q0", 7)
            stamp = path.stat().st_mtime_ns
            st.run_units(root, "base", "R", ["COHEAL_QMIX"], ["Q0"], [7], episodes=4)
            self.assertEqual(path.stat().st_mtime_ns, stamp)            # reused, not retrained
            unit = json.loads(path.read_text())
            self.assertIn("gray_cooperation", unit["selected_validation"]["families"])
            self.assertTrue((root / "base-R" / "logs" / "COHEAL_QMIX-Q0-seed7.log").exists())
            choice = st.stage1_choose(root)
            self.assertIsNone(choice["arms"]["COHEAL_QMIX"]["chosen"])  # 1 of 5 seeds: incomplete


class TimingTests(unittest.TestCase):
    def test_projection_reduces_stage2_r_seeds_only_above_ten_hours(self):
        fast = st.projection({"c2": 1800, "stage1_first_seed": 1800})      # 0.5 + 13.05*0.5 h
        slow = st.projection({"c2": 1800, "stage1_first_seed": 3600})
        self.assertLessEqual(fast["projected_total_hours"], 10)
        self.assertEqual(fast["stage2_r_seeds"], 8)
        self.assertGreater(slow["projected_total_hours"], 10)
        self.assertEqual(slow["stage2_r_seeds"], 6)
        self.assertIsNone(st.projection({})["projected_total_hours"])
        with tempfile.TemporaryDirectory() as root:
            st.record_timing(Path(root), "c2", 100.0)
            st.record_timing(Path(root), "c2", 999.0)                   # first record is kept
            self.assertEqual(json.loads((Path(root) / "timing.json").read_text())["c2"], 100.0)


class C2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from coheal.scenarios.architecture_c2 import C2Spec, _systems
        from coheal.scenarios.correlated_resilience import fit_placement_policy
        _, cls.generator, _, systems, _ = _systems(C2Spec())
        cls.system = systems[0]
        cls.policy = fit_placement_policy([s for s in systems if s.split == "development"], cls.generator)

    def test_central_arms_require_a_controller(self):
        from coheal.scenarios.architecture_c2 import single_role_faults
        from coheal.scenarios.correlated_resilience import evaluate_case
        fault = single_role_faults(self.system)[0][0]
        with self.assertRaises(ValueError):
            evaluate_case(self.system, fault, "GDRR_RULE_ON_R1", self.generator, placement_policy=self.policy)
        with self.assertRaises(ValueError):
            evaluate_case(self.system, fault, "COHEAL_SEED", self.generator, placement_policy=self.policy,
                          central=object())

    def test_co_hosted_controller_is_down_when_r1_is_lost_and_protected_node_is_never_faulted(self):
        from coheal.scenarios.architecture_c2 import run_system, system_faults
        rows = run_system(self.system, self.generator, self.policy)
        faults = system_faults(self.system)
        node = next(r["protected_node"] for r in rows if r["protected_node"])
        self.assertFalse(any(node in fault.failed_uavs for fault, _ in faults))
        for row in rows:
            if row["arm"] == "GDRR_RULE_ON_R1" and row["stratum"] in ("R1_lost", "both_lost"):
                self.assertIsNone(row["controller_log"][0]["controller"])
        self.assertEqual({r["stratum"] for r in rows}, {"R1_lost", "R2_lost", "both_lost"})


if __name__ == "__main__":
    unittest.main()


class C2SweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from coheal.scenarios.architecture_c2 import C2Spec, _systems
        from coheal.scenarios.correlated_resilience import fit_placement_policy
        _, cls.generator, _, systems, _ = _systems(C2Spec())
        cls.system = systems[0]
        cls.policy = fit_placement_policy([s for s in systems if s.split == "development"], cls.generator)

    def test_default_cell_reproduces_c2_and_replicated_waits_for_detection(self):
        from coheal.scenarios.architecture_c2 import run_system
        from coheal.scenarios.c2_sensitivity import run_cell
        c2 = {(r["fault_id"], r["arm"]): r["mission_loss"] for r in run_system(self.system, self.generator, self.policy)}
        cell = run_cell([self.system], self.generator, self.policy, 1.0, 1.0)
        for row in cell:
            if row["arm"] != "GDRR_RULE_REPLICATED":
                self.assertEqual(row["mission_loss"], c2[(row["fault_id"], row["arm"])])
        slow = {(r["fault_id"], r["arm"]): r for r in run_cell([self.system], self.generator, self.policy, 3.0, 1.0)}
        fast = {(r["fault_id"], r["arm"]): r for r in run_cell([self.system], self.generator, self.policy, 0.5, 1.0)}
        r1 = next(f for f, arm in slow if ":R1_lost:" in f and arm == "GDRR_RULE_REPLICATED")
        self.assertGreater(slow[(r1, "GDRR_RULE_REPLICATED")]["controller_log"][0]["shift"],
                           fast[(r1, "GDRR_RULE_REPLICATED")]["controller_log"][0]["shift"])
        self.assertGreaterEqual(slow[(r1, "GDRR_RULE_REPLICATED")]["mission_loss"],
                                fast[(r1, "GDRR_RULE_REPLICATED")]["mission_loss"])

    def test_no_advantage_lists_tied_and_reversed_cells_with_thresholds(self):
        from coheal.scenarios.c2_sensitivity import CONTRASTS, no_advantage, render
        def cell(gap, wtl):
            return {"contrasts": {f"{l}-minus-{r}": {"mean_gap": gap, "ci95_systems": [gap, gap],
                                                     "systems_w_t_l": wtl, "mean_recovery_delay_difference_s": 0.0}
                                  for l, r in CONTRASTS}}
        # Gap reversed at a=0.5, tied at a=1 for d=0.5; better elsewhere; one mixed cell.
        gaps = {(0.5, 0.5): (0.1, [0, 0, 2]), (0.5, 1.0): (0.0, [0, 2, 0]), (0.5, 2.0): (-0.2, [2, 0, 0]),
                (1.0, 0.5): (-0.1, [1, 0, 1]), (1.0, 1.0): (-0.3, [2, 0, 0]), (1.0, 2.0): (-0.4, [2, 0, 0])}
        summary = {f"d={d}|a={a}|R1_lost": cell(*v) for (d, a), v in gaps.items()}
        found = no_advantage(summary, (0.5, 1.0), (0.5, 1.0, 2.0))
        entry = found["R1_lost|COHEAL_SEED-minus-GDRR_RULE_ON_R1"]
        self.assertEqual([(c["detection_delay"], c["activation_scale"], c["status"]) for c in entry["cells"]],
                         [(0.5, 0.5, "reversed"), (0.5, 1.0, "tie"), (1.0, 0.5, "mixed")])
        self.assertEqual(entry["activation_threshold_per_delay"], {"0.5": "<= 1.0", "1.0": "none"})
        self.assertEqual(entry["delay_threshold_per_activation"], {"0.5": "<= 0.5", "1.0": "<= 0.5", "2.0": "none"})
        self.assertNotIn("R1_lost|GDRR_RULE_REPLICATED-minus-GDRR_RULE_ON_R1", found)   # not a CoHeal contrast
        report = {"label": "t", "spec": {"detection_delays": [0.5, 1.0], "activation_scales": [0.5, 1.0, 2.0]},
                  "summary": summary}
        text = render(report)
        self.assertIn("**reversed**", text)
        self.assertIn("d=0.5: a <= 1.0", text)

    def test_activation_scale_slows_the_rebuild_and_validates_inputs(self):
        from coheal.scenarios.architecture_c2 import single_role_faults
        from coheal.scenarios.correlated_resilience import evaluate_case
        from coheal.scenarios.architecture_c2 import CentralRule
        fault = next(f for f, d in single_role_faults(self.system) if d["target_role"] == "R1")
        def loss(scale):
            return evaluate_case(self.system, fault, "GDRR_RULE_ON_R1", self.generator, placement_policy=self.policy,
                                 central=CentralRule("R1"), activation_scale=scale)["outcome"]["mission_loss"]
        self.assertGreater(loss(4.0), loss(1.0))
        with self.assertRaises(ValueError):
            evaluate_case(self.system, fault, "COHEAL_SEED", self.generator, placement_policy=self.policy,
                          activation_scale=0)


class GdrrSensitivityTests(unittest.TestCase):
    """Deviation 3: GDRR P2 x2-episodes report (report code only; no training in this test)."""

    @staticmethod
    def _write(root, arm, config, seed, last5, episodes, recovered):
        path = st.unit_path(root, "base", "R", arm, config, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        families = {"gray_cooperation": {"loss": last5, "recovered": recovered, "n": 4}}
        path.write_text(json.dumps({
            "history": [{"episode": episodes}], "last5_worst_family_mean": last5,
            "previous5_worst_family_mean": last5, "selected_episode": 50,
            "selected_validation": {"worst_family_loss": last5, "families": families},
            "evaluation": {"c0": {"mission_loss": 1.0}, "c1": {"mission_loss": 3.0}},
            "optimizer_updates": 10, "training_seconds": 1.0}), encoding="utf-8")

    def test_compare_reports_missing_runs_collapses_and_fixed_policy_seeds(self):
        from unittest import mock
        from coheal.scenarios import gdrr_sensitivity as gs
        rule = {"gray_cooperation": {"loss": 3.844, "recovered": 4, "n": 4}}
        with tempfile.TemporaryDirectory() as base, tempfile.TemporaryDirectory() as sens:
            base, sens = Path(base), Path(sens)
            for arm in gs.ARMS:
                for seed in (7, 19):
                    self._write(base, arm, "P0", seed, 5.0, 1200, 4)
                    self._write(base, arm, "P2", seed, 10.5 if seed == 7 else 3.844, 1200, 0 if seed == 7 else 4)
                self._write(sens, arm, "P2", 19, 3.844, 2400, 4)           # seed 7 not run yet
            with mock.patch.object(st, "_rule_families", return_value=(rule, None)):
                report = gs.compare(base, sens, seeds=(7, 19))
        p2 = report["arms"]["GDRR_ON_R1"]
        self.assertEqual(p2["P2 x1"]["fixed_policy_seeds"], [7])
        self.assertEqual(p2["P2 x1"]["collapses"], 1)
        self.assertEqual(p2["P2 x1"]["within_rule_level"], 1)
        self.assertEqual(p2["P2 x2"]["missing_seeds"], [7])
        self.assertFalse(p2["P2 x2"]["complete"])
        self.assertEqual(p2["P2 x2"]["per_seed"][19]["episodes"], 2400)
        self.assertEqual(p2["P0 x1"]["per_seed"][7]["development_loss"], 2.0)
        text = gs.render(report)
        self.assertIn("does not change the chosen config", text)
        self.assertIn("missing 7", text)

    def test_non_default_episodes_need_a_separate_root(self):
        import contextlib, io, sys
        from unittest import mock
        from coheal.cli import main
        argv = ["coheal", "step3b-train", "--suite", "base", "--setting", "R", "--arms", "GDRR_ON_R1",
                "--configs", "P2", "--seeds", "7", "--episodes", "2400"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(st, "run_units") as run,                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main()
        run.assert_not_called()                       # refused before any training


class CohealAblationTests(unittest.TestCase):
    """Deviation 4: COHEAL_QMIX ablations change only the declared component."""

    def test_each_ablation_differs_from_coheal_only_in_its_component(self):
        from coheal.scenarios.learned_baselines import options
        for setting in ("R", "A"):
            spec = st.make_spec("base", setting)
            coheal, kind, _ = st.learned_setup("COHEAL_QMIX", spec)
            self.assertEqual(coheal, options("dependency", spec, "COHEAL_QMIX"))   # main arm unchanged
            self.assertEqual(kind, "gru")
            for arm, (mask, operational, seeds) in st.ABLATIONS.items():
                opts, kind, mode = st.learned_setup(arm, spec)
                self.assertEqual((kind, mode, opts["mask_mode"], opts["operational_feature"], opts["seed_enabled"]),
                                 ("gru", mask, mask, operational, seeds and coheal["seed_enabled"]))
                changed = {k for k in opts if opts[k] != coheal.get(k)} - {"operational_feature"}
                expected = ({"mask_mode"} if mask != "dependency" else set()) | ({"seed_enabled"} if not seeds else set())
                self.assertEqual(changed, expected, arm)
        for arm in ("QMIX", "MATRA_ADAPTED"):                                          # baselines unchanged
            spec = st.make_spec("base", "R")
            mode, kind = st.LEARNED[arm]
            self.assertEqual(st.learned_setup(arm, spec), (options(mode, spec, arm), kind, mode))

    def test_ablations_inherit_coheal_config_and_keep_observation_fields(self):
        choice = {"arms": {"COHEAL_QMIX": {"chosen": "Q3"}, "MATRA_ADAPTED": {"chosen": "Q2"}}}
        self.assertEqual({st.chosen_config(choice, arm) for arm in st.ABLATIONS}, {"Q3"})
        self.assertEqual(st.chosen_config(choice, "MATRA_ADAPTED"), "Q2")
        spec = st.make_spec("base", "R")
        case = st.suite_splits("base", spec)["validation"][0]
        audit = st.observation_audit(spec, case, ["COHEAL_QMIX", *st.ABLATIONS])
        self.assertTrue(audit["identical_fields"])
        got = {a: (v["operational"], v["mask"], v["network"], v["seeds"]) for a, v in audit["arms"].items()}
        self.assertEqual(got, {"COHEAL_QMIX": ("dependency", "dependency", "GRU", True),
                               "COHEAL_NO_DEP_MASK": ("dependency", "liveness", "GRU", True),
                               "COHEAL_NO_DEP_OBS": ("liveness", "dependency", "GRU", True),
                               "COHEAL_NO_DEP": ("liveness", "liveness", "GRU", True),
                               "COHEAL_NO_SEED": ("dependency", "dependency", "GRU", False)})


class C2DecisionRetryTests(unittest.TestCase):
    """Deviation 5: a rebuilt controller with no issuable command decides again (sweep only)."""

    @classmethod
    def setUpClass(cls):
        from coheal.scenarios.architecture_c2 import C2Spec, _systems
        from coheal.scenarios.correlated_resilience import fit_placement_policy
        _, cls.generator, _, systems, _ = _systems(C2Spec())
        cls.system = systems[0]
        cls.policy = fit_placement_policy([s for s in systems if s.split == "development"], cls.generator)

    def test_retry_restores_fast_activation_and_leaves_default_cell_unchanged(self):
        from coheal.scenarios.c2_sensitivity import run_cell
        def rows(delay, scale, retry):
            return {(r["fault_id"], r["arm"]): r for r in
                    run_cell([self.system], self.generator, self.policy, delay, scale, decision_retry=retry)}
        old, new = rows(2.0, 0.5, None), rows(2.0, 0.5, 0.5)
        r1 = [key for key in new if ":R1_lost:" in key[0] and key[1] == "GDRR_RULE_ON_R1"]
        self.assertTrue(r1)
        for key in r1:                                    # the first-run artifact, then fixed
            self.assertFalse(old[key]["restored"])
            self.assertTrue(new[key]["restored"])
            replans = [entry for entry in new[key]["controller_log"] if entry["phase"] == "replan"]
            self.assertGreater(len(replans), 1)
            self.assertEqual(replans[0]["commands"], [])  # first decision unchanged: still nothing to issue
            self.assertTrue(replans[-1]["commands"])
        for key in new:                                   # CoHeal R1-lost: unchanged (up to float summation)
            if ":R1_lost:" in key[0] and key[1] == "COHEAL_SEED":
                self.assertAlmostEqual(new[key]["mission_loss"], old[key]["mission_loss"], places=9)
        for fault in {key[0] for key in new if ":plane_loss:" in key[0]}:   # both lost: same fix for every arm
            self.assertEqual(len({round(new[(fault, arm)]["mission_loss"], 9) for arm in
                                  ("COHEAL_SEED", "GDRR_RULE_ON_R1", "GDRR_RULE_REPLICATED")}), 1)
        base_old, base_new = rows(1.0, 1.0, None), rows(1.0, 1.0, 0.5)
        self.assertEqual({k: v["mission_loss"] for k, v in base_old.items()},
                         {k: v["mission_loss"] for k, v in base_new.items()})

    def test_retry_interval_is_validated_and_report_lists_unrestored_cases(self):
        from coheal.scenarios.c2_sensitivity import not_restored, timing_variety, _restoration_section
        from coheal.scenarios.correlated_resilience import evaluate_case
        from coheal.scenarios.architecture_c2 import CentralRule, single_role_faults
        fault = next(f for f, d in single_role_faults(self.system) if d["target_role"] == "R1")
        with self.assertRaises(ValueError):
            evaluate_case(self.system, fault, "GDRR_RULE_ON_R1", self.generator, placement_policy=self.policy,
                          central=CentralRule("R1"), decision_retry=0)
        rows = [{"detection_delay": 2.0, "activation_scale": 4.0, "stratum": "R1_lost", "arm": "GDRR_RULE_ON_R1",
                 "restored": False, "capped_delay": 10.0},
                {"detection_delay": 2.0, "activation_scale": 4.0, "stratum": "R1_lost", "arm": "COHEAL_SEED",
                 "restored": True, "capped_delay": 5.0}]
        missing = not_restored(rows)
        self.assertEqual(missing, {"d=2.0|a=4.0|R1_lost|GDRR_RULE_ON_R1": {"not_restored": 1, "cases": 1}})
        text = "\n".join(_restoration_section({"not_restored": missing, "timing_variety": timing_variety(rows)}))
        self.assertIn("| d=2.0, a=4.0 | R1_lost | GDRR_RULE_ON_R1 | 1/1 |", text)
        self.assertIn("same recovery delay", text)

    def test_compare_runs_counts_changed_cases_and_checks_default_cell(self):
        from coheal.scenarios.c2_sensitivity import compare_runs, render_comparison
        def row(d, a, loss, restored):
            return {"detection_delay": d, "activation_scale": a, "fault_id": "s:R1_lost:host", "stratum": "R1_lost",
                    "arm": "GDRR_RULE_ON_R1", "mission_loss": loss, "restored": restored}
        with tempfile.TemporaryDirectory() as new, tempfile.TemporaryDirectory() as old:
            new, old = Path(new), Path(old)
            (old / "c.jsonl").write_text("\n".join(json.dumps(r) for r in (row(2.0, 0.5, 6.0, False),
                                                                          row(1.0, 1.0, 4.0, True))) + "\n")
            (new / "c.jsonl").write_text("\n".join(json.dumps(r) for r in (row(2.0, 0.5, 4.0, True),
                                                                          row(1.0, 1.0, 4.0 + 1e-12, True))) + "\n")
            result = compare_runs(new, old)
        self.assertTrue(result["default_cell_unchanged"])
        self.assertEqual(result["changed"], {"d=2.0|a=0.5|R1_lost|GDRR_RULE_ON_R1":
                                             {"changed": 1, "cases": 1, "newly_restored": 1}})
        self.assertIn("unchanged: **yes**", render_comparison(result))


class ExperimentDTests(unittest.TestCase):
    """Experiment D (PLAN-D-agent-dependencies.md): the recovery agents' own prerequisites."""

    @staticmethod
    def _env(gray=("", ""), assigned="R1", mask="dependency", timeout=0.0, **durations):
        from coheal.scenarios.learning_demo import DVariant, make_learning_environment
        from coheal.scenarios.learned_baselines import ADVERTISEMENTS
        from coheal.simulation.timeline import Durations
        variant = DVariant(route_active=True, assignments=(assigned,), gray_role=gray[0],
                           gray_prerequisite=gray[1], horizon=14, durations=Durations(**durations))
        return make_learning_environment(variant=variant, mask_mode=mask, resource_aware=True,
                                         advertisements=ADVERTISEMENTS, stale_claim_timeout=timeout)

    def test_existing_scenarios_keep_their_observation_and_catalog(self):
        from coheal.scenarios.learning_demo import LearningVariant, make_learning_environment
        from coheal.scenarios.learned_baselines import ADVERTISEMENTS
        env = make_learning_environment(variant=LearningVariant(route_active=True), resource_aware=True,
                                        advertisements=ADVERTISEMENTS)
        self.assertEqual(len(env.observation_fields), 57)
        self.assertFalse(any(name.startswith("resource:") for name in env.observation_fields))
        self.assertEqual([row[2].action_id for row in env._catalog.values()], ["R1_handoff", "R2_handoff"])

    def test_gray_agent_is_blocked_only_by_the_dependency_mask_and_peer_can_take_over(self):
        for role, prerequisite in (("R1", "power"), ("R2", "compute"), ("R1", "radio")):
            peer = "R2" if role == "R1" else "R1"
            fields = None
            for mask in ("dependency", "liveness", "none"):
                env = self._env((role, prerequisite), role, mask)
                obs, masks = env.reset(), env.get_available_actions()
                fields = fields or env.observation_fields
                self.assertEqual(env.observation_fields, fields)          # same fields for every arm
                index = fields.index(f"resource:{prerequisite}:{'D4' if role == 'R1' else 'D2'}:up")
                self.assertEqual(obs[peer][index], 0.0)                   # the failure is visible to all arms
                self.assertEqual(obs[role][0], -1.0 if mask == "dependency" else 1.0)
                self.assertEqual(any(masks[role][1:]), mask != "dependency")
                self.assertTrue(masks[peer][3])                           # the healthy peer can take the task
            self.assertEqual(len(fields), 63)

    def test_futile_attempt_costs_only_when_failed_commands_hold_locks(self):
        def loss(x_tries, timeout):
            env = self._env(("R1", "power"), "R1", "none", timeout, relay_reassignment=1.5, task_reassignment=.5)
            env.reset()
            done, t = False, 0
            while not done:
                task = next(iter(env.get_global_state(include_history=False)["snapshot"].services.values())).task
                owner = "R2" in task.responsible_role_ids                 # R2 claims until it owns the task, then relays
                actions = {"R1": 2 if (t == 0 and x_tries) else 0, "R2": 2 if owner else 3}
                _, _, done, _ = env.step(actions)
                t += 1
            return env.get_global_state(include_history=False)["mission_loss"]
        self.assertEqual(loss(True, 0.0), loss(False, 0.0))
        self.assertGreater(loss(True, 2.0), loss(False, 2.0))

    def test_suite_d_composition_and_unseen_split(self):
        from collections import Counter
        spec = st.make_spec("d", "R")
        splits = st.suite_splits("d", spec)
        for name in ("train", "validation"):
            combos = {(c.variant.gray_role, c.variant.gray_prerequisite) for c in splits[name]}
            self.assertFalse(combos & set(st.D_UNSEEN))
            self.assertEqual(Counter(st.family(c) for c in splits[name]), {"prereq_seen": 32, "decoy": 16})
        dev = splits["development_eval"]
        self.assertEqual(Counter(st.family(c) for c in dev), {"prereq_seen": 18, "prereq_unseen": 18, "decoy": 12})
        self.assertTrue(all((c.variant.gray_role, c.variant.gray_prerequisite) in st.D_UNSEEN
                            for c in dev if st.family(c) == "prereq_unseen"))
        self.assertTrue(all(c.impossible_reason is None for c in dev))
        choice = {"arms": {"COHEAL_QMIX": {"chosen": "Q3"}, "MATRA_ADAPTED": {"chosen": "Q2"},
                           "QMIX": {"chosen": "Q3"}, "GDRR_IMMORTAL": {"chosen": "P0"}}}
        self.assertEqual([st.chosen_config(choice, arm) for arm in st.D_ARMS], ["Q3", "Q3", "Q2", "Q3", "P0"])


class HeldOutTests(unittest.TestCase):
    """Step 4 (FREEZE.md): held-out suites and frozen-checkpoint evaluation."""

    def test_heldout_suites_use_parent_generator_fresh_seed_and_96_cases(self):
        for suite, (parent, seed) in st.HELDOUT.items():
            spec, dev = st.make_spec(suite, "R"), st.make_spec(parent, "R")
            self.assertEqual(spec.scenario_seed, seed)
            self.assertNotIn(seed, st.SUITE_SEEDS.values())
            self.assertEqual(spec.evaluation_cases, 96)
            held = st.suite_splits(suite, spec)["development_eval"]
            self.assertEqual(len(held), 96)
            self.assertEqual(type(held[0].variant), type(st.suite_splits(parent, dev)["development_eval"][0].variant))
            self.assertNotEqual(st.manifest_sha(spec, st.suite_splits(suite, spec)),
                                st.manifest_sha(dev, st.suite_splits(parent, dev)))
        d = Counter(st.family(c) for c in st.suite_splits("d_h", st.make_spec("d_h", "C2"))["development_eval"])
        self.assertEqual(d, Counter(prereq_seen=36, prereq_unseen=36, decoy=24))
        self.assertEqual(st.make_spec("base_h", "B").train_exclude, ("gray_cooperation",))
        with self.assertRaises(ValueError):
            st.evaluate_heldout(Path(tempfile.gettempdir()), "d", "R", {}, ())

    def test_frozen_checkpoint_reproduces_its_stored_development_results(self):
        root = ARTIFACTS / "step3b-stabilisation"
        spec = st.make_spec("d", "C2")
        splits = st.suite_splits("d", spec)
        cases = splits["development_eval"][:4]
        for arm, config in (("COHEAL_QMIX", "Q3"), ("GDRR_IMMORTAL", "P0")):
            unit = st.unit_path(root, "d", "C2", arm, config, 7)
            if not unit.exists():
                self.skipTest("Experiment D artifacts not present")
            stored = json.loads(unit.read_text(encoding="utf-8"))["evaluation"]
            fresh, digest = st.frozen_evaluate(root, "d", "C2", arm, config, 7, spec, splits, cases)
            self.assertEqual(len(digest), 64)
            for case in cases:
                self.assertEqual(fresh[case.name], stored[case.name], (arm, case.name))
