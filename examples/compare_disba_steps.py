#!/Users/yusong/miniforge3/bin/python
"""Compare a single paired Shen inversion using two disba steps, CPU and CUDA."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from disba import GroupDispersion
from disba._cps import _surf96

from rayleigh_pso.forward import PhysicalForward
from rayleigh_pso.inversion import JointObservation, Observation, joint_wrms, measurement_columns, write_json
from rayleigh_pso.models import physical_parameters, shen

if __package__:
    from .check_winner_groups import rms, stock_curves
else:
    from check_winner_groups import rms, stock_curves


NAMES = ("stock", "tuned", "cpu", "cuda")
BANDS = np.array([0., 2., 5., 10., 20., 30., 40., 50., 75., 100., 150., 200.])


def depth_quadrature(params):
    """Four-node Gauss integration of Vs and squared Vs differences on each spline piece."""
    sed, crust = params[:, 1], params[:, 3]
    moho = sed+crust
    edges = np.unique(np.concatenate([BANDS, sed, sed+.5*crust, moho, .5*(moho+shen.MAX_DEPTH)]))
    points, weights = np.polynomial.legendre.leggauss(4)
    half = .5*np.diff(edges)[:, None]
    z = (edges[:-1, None] + half*(1.+points)).ravel()
    w = (half*weights).ravel()
    np.testing.assert_allclose(w.sum(), shen.MAX_DEPTH)
    return z, w, shen.profile(params, z)


def read_runs(root, obs, bounds):
    data = []
    source = sha256(Path(_surf96.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for name in NAMES:
        path = root / name
        summary = json.loads((path/"summary.json").read_text())
        run = json.loads((path/"batch-000.json").read_text())
        with np.load(path/"batch-000.npz") as archive:
            saved = dict(archive)
        if (summary["observation"] != obs.fingerprint() or summary["bounds"] != sha256(bounds.tobytes()).hexdigest()
                or run["particles"] != 100 or run["iterations"] != 100 or summary["models"] != 10000
                or summary["batch"] != 1 or summary["restarts"] != 1 or summary["failed_group_slots"]):
            raise ValueError(f"inconsistent benchmark inputs or failed slots in {path}")
        expected = "disba" if name in ("stock", "tuned") else name
        if summary["method"] != expected or (expected == "disba" and summary["kernel"] != source):
            raise ValueError(f"unexpected method or disba source in {path}")
        if data:
            for key in ("seeds", "controls"):
                np.testing.assert_array_equal(saved[key], data[0][0][key])
            for key in ("site", "workers", "cpu_set"):
                if summary[key] != data[0][1][key]:
                    raise ValueError(f"mismatched {key}")
        np.testing.assert_array_equal(saved["controls"], run["controls_sha256"])
        np.testing.assert_array_equal(saved["seeds"], run["seeds"])
        np.testing.assert_array_equal(saved["theta"], saved["best_theta"][-1])
        np.testing.assert_array_equal(saved["search"], saved["best_cost"][-1])
        np.testing.assert_allclose(sum(summary["blocks_s"].values()), summary["wall_s"], rtol=0., atol=1.e-6)
        data.append((saved, summary))
    arrays = {k: np.concatenate([row[k] for row, _ in data]) for k in ("theta", "search", "best_c", "best_u")}
    arrays["history"] = np.concatenate([row["best_cost"] for row, _ in data], axis=1)
    return arrays, [s for _, s in data], int(data[0][0]["seeds"][0])


def assess(args):
    site = json.loads((args.root/"tuned"/"summary.json").read_text())["site"]
    row = next(s for s in json.loads(args.grid.read_text())["sites"] if s["site"] == site)
    obs = JointObservation(*(Observation(*np.asarray(row[name], dtype=float).T) for name in ("phase", "group")))
    bounds = shen.regional_bounds(row["parameter_bounds"])
    a, summaries, seed = read_runs(args.root, obs, bounds)
    dt = [s["solver"]["dt"] for s in summaries[:2]]
    if dt[0] != .025 or dt[1] == dt[0] or not shen.admissible(a["theta"], bounds).all():
        raise ValueError("check the steps and the regional prior")
    params = physical_parameters(a["theta"], shen.PRIOR, bounds=bounds)
    layers = shen.layers(params)
    roots = PhysicalForward(obs.periods, native_dir=args.native_dir, prior=shen.PRIOR).solve(layers)
    if not roots["valid"].all():
        raise RuntimeError("missing FP64 phase root")
    c = roots["c"][:, measurement_columns(obs.periods, obs.phase)]
    profiles = np.ascontiguousarray(layers.transpose(0, 2, 1))
    trials = [stock_curves(p, obs.phase.periods, obs.group_periods) for p in profiles]
    stock_c, _, raw, _, u, previous = map(np.stack, zip(*trials))
    np.testing.assert_allclose(u, previous, atol=1.e-8, rtol=0.)
    tuned = np.stack([GroupDispersion(*p, dc=.005, dt=dt[1])(obs.group_periods).velocity for p in profiles])
    np.testing.assert_allclose(a["best_c"][:2], stock_c[:2], rtol=0., atol=1.e-11)
    np.testing.assert_allclose(a["best_u"][:2], [raw[0, 0], tuned[1]], rtol=0., atol=1.e-11)

    def scores(phase, group):
        return joint_wrms(phase, np.isfinite(phase), group, np.isfinite(group), obs)

    np.testing.assert_allclose(scores(a["best_c"], a["best_u"])[0], a["search"], atol=1.e-12, rtol=0.)
    joint, phase, group = scores(c, u)
    np.testing.assert_allclose(joint, [s["wrms_best"] for s in summaries], rtol=0., atol=1.e-6)
    z, w, vs = depth_quadrature(params)
    info = dict(site=site, seed=seed, dt=dt, band_edges_km=BANDS.tolist(), methods={}, pairs={},
                reference_convergence_mps=float(1000.*np.max(abs(u-previous))))
    for i, name in enumerate(NAMES):
        s = summaries[i]
        means = [float(np.average(vs[i], weights=w*((z>lo) & (z<hi)))) for lo, hi in zip(BANDS, BANDS[1:])]
        info["methods"][name] = dict(wall_s=s["wall_s"], speedup=summaries[1]["wall_s"]/s["wall_s"],
            search=float(a["search"][i]), joint=float(joint[i]), phase=float(phase[i]), group=float(group[i]),
            sediment_km=float(params[i, 1]), moho_km=float(params[i, 1]+params[i, 3]), mean_vs_kms=means,
            phase_residual_mps=float(1000.*rms(c[i]-obs.phase.observed)),
            group_residual_mps=float(1000.*rms(u[i]-obs.group.observed)),
            solver_group_rmse_mps=float(1000.*rms(a["best_u"][i]-u[i])),
            stock_group_rmse_mps=float(1000.*rms(raw[i, 0]-u[i])),
            tuned_group_rmse_mps=float(1000.*rms(tuned[i]-u[i])))
    for i, j in combinations(range(len(NAMES)), 2):
        delta = (vs[i]-vs[j])*1000.
        def vs_rms(lo, hi):
            return float(np.sqrt(np.average(delta**2, weights=w*((z>lo) & (z<hi)))))
        info["pairs"][NAMES[i]+"_"+NAMES[j]] = dict(
            vs_0_200=vs_rms(0, 200), vs_0_50=vs_rms(0, 50), vs_50_100=vs_rms(50, 100),
            vs_100_200=vs_rms(100, 200), phase_mps=float(1000.*rms(c[i]-c[j])),
            group_mps=float(1000.*rms(u[i]-u[j])))
    info["same_four_models_rmse_mps"] = [float(1000.*rms(v-u)) for v in (raw[:, 0], tuned)]
    # Preserve the discontinuities on both sides of the sediment base and Moho.
    jumps = np.unique(np.r_[params[:, 1], params[:, 1]+params[:, 3]])
    depth = np.unique(np.r_[np.arange(0., 200.01, .05), jumps, np.maximum(jumps-1.e-8, 0.)])
    np.savez(args.root/"result_models.npz", methods=NAMES, depth=depth, vs=shen.profile(params, depth),
             parameters=params, parameter_names=shen.PARAMETERS, periods=obs.phase.periods,
             group_periods=obs.group_periods, phase=c, group=u, **a)
    write_json(args.root/"comparison.json", info)
    print(json.dumps(info, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path, help="parent of stock, tuned, cpu and cuda runs")
    parser.add_argument("--native-dir", type=Path, default=Path("build/native"))
    assess(parser.parse_args())
