import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rayleigh_pso.forward import GuidedForward, PackedGroupVelocity, PhysicalForward, solve_physical
from rayleigh_pso.global_guide import GlobalBracketGuide
from rayleigh_pso.inversion import JointObservation, Observation, dispersion_order, invert, invert_route, joint_wrms, wrms
from rayleigh_pso.models import full_layers
from rayleigh_pso.native import build_native


class TestCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        # Exercise training on the small physics fixtures without thousands of solves.
        budgets = patch.multiple("rayleigh_pso.forward", LOCAL_UPDATE_MODELS=32, MODELS_PER_FEEDBACK=1)
        budgets.start()
        cls.addClassCleanup(budgets.stop)
        build = TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.native = Path(build.name)
        build_native(native_dir=cls.native)
        fixture = Path(__file__).resolve().parents[1] / "examples/reference_curves.npz"
        with np.load(fixture, allow_pickle=False) as data:
            cls.periods = data["periods"]
            cls.truths = dict(zip(data["cases"], data["theta"]))
            cls.phase = dict(zip(data["cases"], data["clean"]))

    def observation(self, case):
        return Observation(self.periods, self.phase[case], np.full_like(self.periods, .03))

    def solver(self, periods=None, **options):
        if "checkpoint" not in options:
            options.setdefault("training_policy", "fixed")
        return GuidedForward(self.periods if periods is None else periods, native_dir=self.native,
                             workers=2, **options)

    def physical(self, theta, periods=None):
        return solve_physical(full_layers(theta), self.periods if periods is None else periods,
                              native_dir=self.native, workers=2)

    def test_packed_model_layers_match_reference(self):
        rng = np.random.default_rng(310)
        theta = np.vstack((np.zeros(13), np.ones(13), rng.random((64, 13))))
        kernel = self.solver()._kernel
        for prior in ("continental", "dong"):
            packed = kernel.elastic_models(theta, prior)
            np.testing.assert_array_equal(packed, full_layers(theta, prior))
            self.assertIs(kernel.elastic_models(theta[::-1], prior, out=packed), packed)
            np.testing.assert_array_equal(packed, full_layers(theta[::-1], prior))

    def test_physical_solver_reuses_buffers_with_independent_results(self):
        with self.assertRaisesRegex(ValueError, "elastic models must have shape"):
            solve_physical(np.zeros((1, 300, 4)), self.periods, native_dir=self.native / "absent")
        solver = PhysicalForward(self.periods, native_dir=self.native, workers=2)
        models = full_layers(np.stack([self.truths["lvz"], self.truths["soft"]]))
        first = solver.solve(models)
        reversed_models = solver.solve(models[::-1])
        one_model = solver.solve(models[:1])
        for key in ("c", "valid", "model_cutoff_brackets", "model_fallback_evaluations"):
            np.testing.assert_array_equal(first[key], reversed_models[key][::-1])
            np.testing.assert_array_equal(first[key][:1], one_model[key])
        self.assertEqual(first["n_eval"], reversed_models["n_eval"])
        self.assertEqual(first["n_eval"], first["scan_evaluations"] + first["refine_evaluations"])

    def test_analytic_halfspace(self):
        vp, vs = 6.2, 3.5
        ratio = (vs / vp)**2
        x = np.roots([1., -8., 24. - 16. * ratio, -16. * (1. - ratio)])
        root, = x.real[(x.imag == 0.) & (x.real > 0.) & (x.real < 1.)]
        layers = np.tile([.5, vp, vs, 2.7], (1, 301, 1))
        layers[:, -1, 0] = 0.
        solved = solve_physical(layers, [8., 10., 20., 50.], native_dir=self.native)
        self.assertTrue(solved["valid"].all())
        np.testing.assert_allclose(solved["c"], vs * np.sqrt(root), atol=3e-6, rtol=2e-6)
        self.assertGreater(solved["n_eval"], 0)
        periods = [8., 10., 20., 50.]
        solver = self.solver(periods, group_periods=[10., 50.])
        with patch.object(solver._compute, "elastic_models", return_value=layers):
            joint = solver.solve(self.truths["monotone"][None, :])
        self.assertTrue(joint["group_valid"].all())
        np.testing.assert_allclose(joint["u"], vs * np.sqrt(root), atol=3e-6, rtol=2e-6)
        np.testing.assert_array_equal(joint["c"], solved["c"])
        supplied = solved["c"][:, [1, 3]].copy() + 2e-6
        check = PackedGroupVelocity([10., 50.], native_dir=self.native, workers=2).solve(layers, supplied)
        np.testing.assert_allclose(check["u"], vs * np.sqrt(root), atol=1e-9, rtol=0.)
        np.testing.assert_array_equal(supplied, solved["c"][:, [1, 3]] + 2e-6)

    def test_shen_variable_layer_thickness_in_phase_and_group(self):
        prior = "shen2016"
        build_native(native_dir=self.native, prior=prior)
        periods = [10., 20., 35., 60.]
        # Both stacks describe 30 km of crust over one uniform mantle,
        # with different sampling and nominal half-space top depths.
        uniform = np.tile([.5, 7.8, 4.35, 3.3], (1, 301, 1))
        uniform[0, :60, 1:] = [5.9, 3.25, 2.65]
        variable = np.tile([170./390., 7.8, 4.35, 3.3], (1, 401, 1))
        variable[0, :10] = [3., 5.9, 3.25, 2.65]
        uniform[0, -1, 0] = variable[0, -1, 0] = 0.
        c0 = solve_physical(uniform, periods, native_dir=self.native, workers=2)["c"]
        c1 = solve_physical(variable, periods, native_dir=self.native, workers=2, prior=prior)["c"]
        self.assertTrue(np.isfinite(c0).all() and np.isfinite(c1).all())
        np.testing.assert_allclose(c1, c0, atol=2e-9, rtol=0.)
        u0 = PackedGroupVelocity(periods, native_dir=self.native, workers=2).solve(uniform, c0)["u"]
        u1 = PackedGroupVelocity(periods, native_dir=self.native, workers=2, prior=prior).solve(variable, c1)["u"]
        self.assertTrue(np.isfinite(u0).all() and np.isfinite(u1).all())
        np.testing.assert_allclose(u1, u0, atol=2e-8, rtol=0.)

    def test_joint_observation_with_distinct_period_grids(self):
        phase = self.observation("monotone")
        extra_period = (self.periods[1] + self.periods[2]) / 2.
        periods = np.union1d(self.periods[1::3], [extra_period])
        theta = self.truths["monotone"][None, :]
        dt = .002
        high = self.physical(theta, periods / (1. + dt))["c"][0]
        low = self.physical(theta, periods / (1. - dt))["c"][0]
        observed = 2.*dt / ((1.+dt)/high - (1.-dt)/low)
        group = Observation(periods, observed, np.full_like(periods, .03))
        obs = JointObservation(phase, group)
        solver = GuidedForward.from_observation(obs, native_dir=self.native, workers=2)
        np.testing.assert_array_equal(solver.periods, np.union1d(phase.periods, group.periods))
        solved = solver.solve(theta)
        np.testing.assert_allclose(solved["u"][0], group.observed, atol=2e-4, rtol=0.)

        result = invert(solver, obs, particles=8, iterations=3)
        history = result.trajectory
        np.testing.assert_array_equal(history["group_periods"], group.periods)
        c, u = history["best_c"][-1:], history["best_u"][-1:]
        scores = joint_wrms(c, np.isfinite(c), u, np.isfinite(u), obs)
        for key, score in zip(("best_wrms", "best_phase_wrms", "best_group_wrms"), scores):
            self.assertAlmostEqual(result.summary[key], score[0])
        self.assertGreater(result.summary["group_evaluations"], 0)

    def test_guidance_matches_unhinted_physics(self):
        solver = self.solver()
        initial = solver.guide.fingerprint()
        rng = np.random.default_rng(685)
        theta = self.truths["lvz"] + rng.normal(0., .006, size=(8, 13))
        for i in range(8):
            theta += rng.normal(0., .004, size=theta.shape)
            solved = solver.solve(theta)
            reference = self.physical(theta)
            np.testing.assert_array_equal(solved["valid"], reference["valid"])
            np.testing.assert_allclose(solved["c"], reference["c"], atol=3e-6, rtol=2e-6)
            if i < 4:
                self.assertEqual(solved["window_slots"], 0)
            else:
                self.assertGreater(solved["window_slots"], 0)
        self.assertEqual(solver.finish()["optimizer_steps"], 8)
        self.assertNotEqual(initial, solver.guide.fingerprint())

    def test_wrong_window_falls_back(self):
        solver = self.solver()
        theta = np.tile(self.truths["monotone"], (8, 1))
        for _ in range(4):
            solver.solve(theta)

        def bad_window(x, base, scale):
            return torch.full_like(base, -5.), torch.full_like(scale, .00005), None

        with patch.object(solver.guide, "hints", side_effect=bad_window):
            solved = solver.solve(theta)
        reference = self.physical(theta)
        self.assertGreater(solved["fallback_slots"], 0)
        np.testing.assert_array_equal(solved["valid"], reference["valid"])
        np.testing.assert_allclose(solved["c"], reference["c"], atol=3e-6, rtol=2e-6)

    def test_missing_observations_and_missing_roots(self):
        obs = Observation([8., 10., 12.], [3., np.nan, 3.1], [.01, .02, .02])
        np.testing.assert_array_equal(obs.periods, [8., 12.])
        c = np.array([[3.01, 3.12], [3.01, np.nan], [3.01, 3.12]])
        valid = np.array([[True, True], [True, False], [False, True]])
        score = wrms(c, valid, obs)
        self.assertAlmostEqual(score[0], 1.)
        self.assertTrue(np.isinf(score[1:]).all())
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            Observation([8., 8.], [3., 3.], [.01, .01])

    def test_single_period_online(self):
        solver = self.solver([10.])
        theta = np.tile(self.truths["monotone"], (10, 1))
        for _ in range(5):
            result = solver.solve(theta)
        self.assertTrue(result["valid"].all())
        self.assertEqual(result["window_slots"], len(theta))
        self.assertEqual(solver.guide.radius.shape, (1,))

    def test_returned_validity_is_independent_of_guide_history(self):
        solver = self.solver([10.])
        theta = self.truths["monotone"][None, :]
        solved = solver.solve(theta)
        self.assertTrue(solved["valid"].all())
        solved["valid"].fill(False)
        self.assertTrue(solver._batch.previous_valid.all())

    def test_global_replay_bootstraps_resumes_and_freezes(self):
        rng = np.random.default_rng(329)
        theta = self.truths["lvz"] + rng.normal(0., .015, size=(40, 13))
        solver = self.solver(replay="both")
        self.assertEqual(solver.solve(theta)["global_window_slots"], 0)
        for i in range(1, 5):
            solver.solve(theta + i * .001)
        self.assertGreater(solver.transfer_status()["local_samples"], 0)
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "guide.pt"
            untouched = Path(folder) / "frozen.pt"
            solver.save_checkpoint(checkpoint)
            self.assertTrue(solver.transfer_status()["global_ready"])
            self.assertEqual(solver.transfer_status()["global_samples"]
                             + solver.transfer_status()["calibration_samples"], len(theta))

            frozen = self.solver(checkpoint=checkpoint, frozen=True)
            before = frozen.transfer_status()
            guided = frozen.solve(theta)
            self.assertGreater(guided["global_window_slots"], 0)
            physical = self.physical(theta)
            np.testing.assert_array_equal(guided["valid"], physical["valid"])
            np.testing.assert_allclose(guided["c"], physical["c"], atol=3e-6, rtol=2e-6)
            later = frozen.solve(theta + .001)
            self.assertEqual(later["global_window_slots"], 0)
            self.assertGreater(later["window_slots"], 0)
            frozen.save_checkpoint(untouched)
            self.assertEqual(frozen.transfer_status(), before)
            self.assertEqual(frozen.guide.fingerprint(), solver.guide.fingerprint())
            self.assertEqual(frozen.global_guide.fingerprint(), solver.global_guide.fingerprint())
            original = torch.load(checkpoint, weights_only=True)["transfer"]
            copy = torch.load(untouched, weights_only=True)["transfer"]
            for a, b in ((original["local"], copy["local"]),
                         (original["global"]["replay"], copy["global"]["replay"]),
                         (original["global"]["calibration"], copy["global"]["calibration"])):
                torch.testing.assert_close(a, b, equal_nan=True)
            torch.testing.assert_close(original["global"]["radius"], copy["global"]["radius"])

            resumed = self.solver(checkpoint=checkpoint)
            solver.reset_history()
            for batch in (theta, theta + .001):
                a, b = solver.solve(batch), resumed.solve(batch)
                self.assertEqual(a["n_eval"], b["n_eval"])
                np.testing.assert_array_equal(a["c"], b["c"])
            solver.finish()
            resumed.finish()
            self.assertEqual(resumed.guide.fingerprint(), solver.guide.fingerprint())
            self.assertEqual(resumed.global_guide.fingerprint(), solver.global_guide.fingerprint())

    @patch("rayleigh_pso.forward.GLOBAL_UPDATE_MODELS", 32)
    def test_model_budget_carries_across_resets_and_checkpoints(self):
        solver = self.solver([10.], replay="both")
        theta = np.tile(self.truths["monotone"], (8, 1))
        for _ in range(3):
            self.assertTrue(solver.solve(theta)["valid"].all())
        self.assertEqual(solver.finish()["optimizer_steps"], 0)
        self.assertEqual(solver.finish()["pending_models"], 24)
        self.assertEqual(solver.global_guide.steps, 96)
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "guide.pt"
            solver.save_checkpoint(checkpoint)
            resumed = self.solver([10.], checkpoint=checkpoint)
            solver.reset_history()
            for current in (solver, resumed):
                self.assertTrue(current.solve(theta)["valid"].all())
                self.assertEqual(current.finish()["optimizer_steps"], 4)
                self.assertEqual(current.finish()["pending_models"], 0)
                self.assertEqual(current.global_guide.steps, 96)
            self.assertEqual(solver.guide.fingerprint(), resumed.guide.fingerprint())
            for _ in range(3):
                for current in (solver, resumed):
                    current.reset_history()
                    current.solve(theta)
            solver.finish()
            resumed.finish()
            self.assertEqual(solver.global_guide.steps, 108)
            self.assertEqual(solver.global_guide.fingerprint(), resumed.global_guide.fingerprint())

    def test_reproducible_pso_and_reload(self):
        obs = self.observation("lvz")
        kwargs = dict(particles=24, iterations=8, seed=2025)
        with TemporaryDirectory() as folder:
            output = Path(folder) / "first"
            first = invert(self.solver(), obs, output=output, **kwargs)
            same = invert(self.solver(), obs, **kwargs)
            for key in ("best_theta", "best_c", "best_cost", "local_evaluations"):
                np.testing.assert_array_equal(first.trajectory[key], same.trajectory[key])
            self.assertEqual(first.summary["controls_sha256"], same.summary["controls_sha256"])
            self.assertEqual(first.summary["weights_after"], same.summary["weights_after"])
            self.assertTrue(np.all(np.diff(first.trajectory["best_cost"]) <= 0.))
            self.assertTrue((output / "summary.json").is_file())

            model = first.trajectory["best_theta"][-1:]
            reference = self.physical(model)
            np.testing.assert_allclose(reference["c"][0], first.trajectory["best_c"][-1], atol=3e-6, rtol=2e-6)

            checkpoint = output / "guide_after.pt"
            resumed = self.solver(checkpoint=checkpoint)
            self.assertEqual(resumed.guide.fingerprint(), first.summary["weights_after"])
            self.assertTrue(resumed.guide.optimizer.state)
            newer = invert(resumed, obs, **kwargs)
            self.assertEqual(newer.summary["weights_before"], first.summary["weights_after"])
            self.assertEqual(newer.summary["optimizer_steps_total"], 2 * first.summary["optimizer_steps_total"])
            self.assertNotEqual(newer.summary["weights_after"], first.summary["weights_after"])
            with self.assertRaisesRegex(ValueError, "checkpoint periods"):
                self.solver([10.], checkpoint=checkpoint)
            with self.assertRaises(FileExistsError):
                invert(resumed, obs, output=output, **kwargs)

    def test_adaptive_budget_and_checkpoint(self):
        rng = np.random.default_rng(691)
        theta = rng.uniform(.25, .75, (64, 13))
        solver = self.solver([10.], training_policy="adaptive", replay="both")
        solver.reset_history(iterations=8)
        solver.solve(theta)
        solver.solve(theta + .001)
        short = solver.finish()
        self.assertEqual(solver.guide.architecture, "96x3")
        self.assertEqual(short["updates"], 1)
        self.assertLessEqual(short["fit_models"], short["local_row_limit"])
        self.assertEqual(short["global_optimizer_steps"], 0)
        guided = solver.solve(theta + .002)
        reference = self.physical(theta + .002, [10.])
        np.testing.assert_array_equal(guided["valid"], reference["valid"])
        np.testing.assert_allclose(guided["c"], reference["c"], atol=3e-6, rtol=2e-6)
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "adaptive.pt"
            solver.save_checkpoint(checkpoint)
            resumed = self.solver([10.], checkpoint=checkpoint)
            for current in (solver, resumed):
                current.reset_history(iterations=100)
                for shift in range(7):
                    current.solve(np.tile(theta, (16, 1)) + shift * .001)
            self.assertEqual(resumed.finish(), solver.finish())
            self.assertEqual(resumed.finish()["policy"], "adaptive")
            self.assertGreater(resumed.finish()["update_every_models"], short["update_every_models"])
            self.assertGreater(resumed.finish()["updates"], 0)
            self.assertEqual(resumed.guide.fingerprint(), solver.guide.fingerprint())
            self.assertEqual(resumed.global_guide.fingerprint(), solver.global_guide.fingerprint())

    def test_adaptive_window_pressure_and_oversized_batch(self):
        solver = self.solver([10.], training_policy="adaptive")
        training = solver._training
        theta = np.random.default_rng(81).uniform(.1, .8, (64, 13))
        solver.solve(theta)
        solver.solve(theta + .001)
        self.assertTrue(solver.guide.ready)
        training.configure(1024, 100)
        self.assertLess(training.interval, training.warm_interval)
        self.assertLessEqual(training.sample_count(2 * training.warm_interval), 128)
        # No additional physical calls are needed to test the budget transition.
        with patch.object(training, "fit_local") as fit:
            training.pending = [object()]
            for fallback, refresh in ((0, False), (5, False), (7, True), (5, True), (4, False)):
                training.observe(2 * training.interval, None, None, 1,
                                 {"window_slots": 100, "fallback_slots": fallback})
                fit.assert_called_with(1, 1)
                self.assertEqual(training.interval, training.refresh_interval if refresh else training.warm_interval)
                self.assertEqual(training.sample_limit, 128 if refresh else 96)

    def test_legacy_checkpoint_expands_with_adam_history(self):
        theta = np.random.default_rng(418).uniform(.2, .8, (16, 13))
        old = self.solver([10.], replay="both")
        old.solve(theta)
        old.solve(theta + .001)
        old.solve(theta + .002)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "old.pt"
            old.save_checkpoint(path)
            state = torch.load(path, map_location="cpu", weights_only=True)
            del state["architecture"]
            del state["model_budget"]["policy"]
            torch.save(state, path)
            merged = self.solver([10.], checkpoint=path)
            frozen = self.solver([10.], checkpoint=path, frozen=True)
            self.assertEqual(frozen.guide.fingerprint(), old.guide.fingerprint())
            self.assertEqual(merged.guide.architecture, "96x3")
            self.assertEqual(merged.guide.steps, old.guide.steps)
            self.assertEqual(merged.finish()["pending_models"], old.finish()["pending_models"])
            x = torch.from_numpy(np.random.default_rng(391).normal(size=(16, 1, 36)).astype(np.float32))
            with torch.no_grad():
                torch.testing.assert_close(merged.guide(x), old.guide(x), atol=2e-6, rtol=2e-6)
            for source, target in zip(old.guide.weights, merged.guide.weights):
                legacy = old.guide.optimizer.state[source]
                expanded = merged.guide.optimizer.state[target]
                region = tuple(slice(n) for n in source.shape)
                torch.testing.assert_close(legacy["step"], expanded["step"])
                torch.testing.assert_close(legacy["exp_avg"], expanded["exp_avg"][region])
                torch.testing.assert_close(legacy["exp_avg_sq"], expanded["exp_avg_sq"][region])

    def test_global_residual_calibration_and_reload(self):
        device = torch.device("cpu")
        guide = GlobalBracketGuide([10., 20.], 4, device, refine=True)
        theta = torch.from_numpy(np.random.default_rng(12).random((256, 13), dtype=np.float32))
        with torch.no_grad():
            for parameter in guide.network.parameters():
                parameter.zero_()
            baseline = guide(theta)[0]
            residual = .4 * (theta[:, 0] - .5) * (theta[:, 1] - .5)
            roots = baseline + residual[:, None] * torch.tensor([1., .7])
            guide.observe(theta, roots, torch.ones_like(roots, dtype=torch.bool))
            guide.calibrate()
            self.assertIsNotNone(guide.residual_weights)
            calibrated = guide(theta)[0]
            self.assertLess((calibrated - roots).abs().mean(), (baseline - roots).abs().mean() / 2)
            resumed = GlobalBracketGuide([10., 20.], 9, device, refine=True)
            resumed.restore(guide.checkpoint())
            self.assertEqual(resumed.fingerprint(), guide.fingerprint())
            for actual, expected in zip(resumed.hints(theta), guide.hints(theta)):
                torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def test_dispersion_order_and_inheritance(self):
        first, second, third = [
            Observation([10., 20.], [3. + delta, 3.1 + delta], [.1, .1]) for delta in (0., .6, .15)
        ]
        order, distances = dispersion_order([first, second, third])
        self.assertEqual(order, [0, 2, 1])
        self.assertAlmostEqual(distances[0, 2], .15 / np.hypot(.1, .1))
        np.testing.assert_array_equal(distances, distances.T)
        sites = list(zip(("monotone", "soft", "lvz"), (first, second, third)))
        with TemporaryDirectory() as folder:
            output = Path(folder) / "similarity"
            selection = invert_route(sites, output, native_dir=self.native, workers=2, particles=16, iterations=5,
                                     training_policy="fixed")
            self.assertEqual(selection["visit_order"], ["monotone", "lvz", "soft"])
            self.assertEqual(selection["completed"], selection["visit_order"])
            self.assertEqual(selection["seeds"], {"monotone": 2025, "soft": 2026, "lvz": 2027})

            previous_hash = selection["initial_guide_weights"]
            controls_by_site = {}
            for site in selection["visit_order"]:
                summary = json.loads((output / site / "summary.json").read_text())
                current = self.solver([10., 20.], checkpoint=output / site / "guide_after.pt")
                self.assertEqual(summary["weights_before"], previous_hash)
                self.assertEqual(summary["weights_after"], current.guide.fingerprint())
                self.assertNotEqual(previous_hash, current.guide.fingerprint())
                previous_hash = summary["weights_after"]
                controls_by_site[site] = summary["controls_sha256"]

            input_order = Path(folder) / "input"
            alternate = invert_route(sites, input_order, order="input", native_dir=self.native,
                                     workers=2, particles=16, iterations=5)
            self.assertEqual(alternate["visit_order"], alternate["input_order"])
            self.assertEqual(alternate["seeds"], selection["seeds"])
            for site, expected in controls_by_site.items():
                summary = json.loads((input_order / site / "summary.json").read_text())
                self.assertEqual(summary["controls_sha256"], expected)

    def test_route_with_different_observed_periods(self):
        a = Observation([8., 10.], [3., 3.2], [.03, .03])
        b = Observation([10., 20.], [3.2, 3.5], [.03, .03])
        with self.assertRaisesRegex(ValueError, "same effective period"):
            dispersion_order([a, b])
        with TemporaryDirectory() as folder:
            output = Path(folder) / "route"
            result = invert_route([("a", a), ("b", b)], output, order="input",
                                  native_dir=self.native, workers=2, particles=8, iterations=4)
            self.assertEqual(result["periods"], [8., 10., 20.])
            with np.load(output / "b" / "trajectory.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["periods"], b.periods)
                self.assertEqual(data["best_c"].shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
