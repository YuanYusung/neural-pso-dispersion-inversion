import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rayleigh_pso.forward import GuidedForward, solve_physical
from rayleigh_pso.inversion import Observation, dispersion_order, invert, invert_route, wrms
from rayleigh_pso.models import full_layers
from rayleigh_pso.native import build_native


class TestCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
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
        return GuidedForward(self.periods if periods is None else periods, native_dir=self.native,
                             workers=2, **options)

    def physical(self, theta, periods=None):
        return solve_physical(full_layers(theta), self.periods if periods is None else periods,
                              native_dir=self.native, workers=2)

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
            selection = invert_route(sites, output, native_dir=self.native, workers=2, particles=16, iterations=5)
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
