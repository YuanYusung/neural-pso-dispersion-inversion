#!/Users/yusong/miniforge3/bin/python
"""Cross-evaluate one matched batch of saved Shen PSO winners without rerunning PSO.

Run with --cuda-only first if the CUDA and stock disba environments differ.
The second run can read that file via --cuda-results. Only the aggregate report
is printed. Per-model curves stay in the requested output directory.
"""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
import torch

from rayleigh_pso.forward import GuidedForward, PackedGroupVelocity, PhysicalForward
from rayleigh_pso.inversion import JointObservation, Observation, joint_wrms, measurement_columns, write_json
from rayleigh_pso.models import full_layers, shen


STEPS = .025 / 2.**np.arange(5)
ARMS = ("disba", "cpu", "cuda")


def load_batch(args):
    row = next(r for r in json.loads(args.grid.read_text())["sites"] if r["site"] == args.site)
    obs = JointObservation(*(Observation(*np.array(row[key], dtype=float).T) for key in ("phase", "group")))
    bounds = shen.regional_bounds(row["parameter_bounds"])
    winners, search, controls = [], [], None
    for method in ARMS:
        folder = getattr(args, method)
        meta = json.loads((folder / "batch-000.json").read_text())
        if (meta["backend"] != method or meta["observation_sha256"] != obs.fingerprint()
                or meta["prior"] != shen.PRIOR):
            raise ValueError(f"wrong method or observations in {folder}")
        if method == "disba" and meta["transfer"].get("dt", .025) != .025:
            raise ValueError("supply the default dt=0.025 run here, or use compare_disba_steps.py for tuned runs")
        seed_start = row["seed_start"]
        if (folder / "summary.json").is_file():
            summary = json.loads((folder / "summary.json").read_text())
            seed_start = summary.get("seed_start", seed_start)
            if summary["bounds"] != sha256(bounds.tobytes()).hexdigest():
                raise ValueError(f"wrong regional bounds in {folder}")
        with np.load(folder / "batch-000.npz") as saved:
            for name, key in (("seeds", "seeds"), ("controls", "controls_sha256"), ("search", "best_wrms")):
                np.testing.assert_array_equal(saved[name], meta[key])
            if controls is None:
                controls = saved["controls"]
                seeds = np.arange(len(controls)) + seed_start
                kernel = meta["kernel_sha256"]
            np.testing.assert_array_equal(saved["seeds"], seeds)
            np.testing.assert_array_equal(saved["controls"], controls)
            winners.append(saved["theta"])
            search.append(saved["search"])
    theta = np.concatenate(winners)
    if not shen.admissible(theta, bounds).all():
        raise ValueError("winner outside prior")
    return obs, bounds, theta, np.array(search), seeds, kernel


def guided_curves(obs, bounds, theta, native, backend, **options):
    solver = GuidedForward.from_observation(obs, backend=backend, native_dir=native, prior=shen.PRIOR,
                                            bounds=bounds, cuda_threads=32, frozen=True, **options)
    data = solver.solve(theta)
    if not (data["valid"].all() and data["group_valid"].all()):
        raise RuntimeError(f"missing {backend} roots")
    return data["c"][:, measurement_columns(obs.periods, obs.phase)], data["u"]


def polish(profile, periods, centers):
    # Keep disba's own signed matrix and mode. Only tighten its phase-root tolerance.
    from disba._cps._surf96 import dltar4
    if np.min(profile[2]) <= 0.:
        raise ValueError("only dry elastic profiles are supported")
    matrix = np.empty((5, 5))
    roots = np.empty_like(centers)
    for j, (t, c) in enumerate(zip(periods, centers)):
        w = 2.*np.pi/t

        def equation(v):
            return dltar4(w/v, w, *profile, -1, matrix)

        width = 1.e-5*c
        roots[j] = brentq(equation, c-width, min(c+width, np.nextafter(profile[2, -1], 0.)), xtol=1.e-14)
    return roots


def stock_curves(profile, phase_periods, periods):
    """Direct public velocities and d(omega)/dk from independently refined phase roots."""
    from disba import GroupDispersion, PhaseDispersion
    phase = PhaseDispersion(*profile, dc=.005)

    def evaluate(solver, axis):
        result = solver(axis, mode=0, wave="rayleigh")
        np.testing.assert_array_equal(result.period, axis)
        return result.velocity

    raw, precise = [], []
    for h in STEPS:
        h = float(h)
        raw.append(evaluate(GroupDispersion(*profile, dc=.005, dt=h), periods))
        t1, t2 = periods/(1.+h), periods/(1.-h)
        c1, c2 = evaluate(phase, t1), evaluate(phase, t2)

        def secant(a, b):
            return 2.*h / ((1.+h)/a - (1.-h)/b)

        np.testing.assert_allclose(raw[-1], secant(c1, c2), atol=2e-10, rtol=0.)
        precise.append(secant(polish(profile, t1, c1), polish(profile, t2, c2)))
    # Extrapolate dk/domega, then take its reciprocal. Compare two successive
    # sixth-order estimates to test convergence without using any package derivatives.
    q = 1./np.array(precise)
    for scale in (4., 16.):
        q = (scale*q[1:] - q[:-1])/(scale-1.)
    union = np.union1d(phase_periods, periods)
    at_group = evaluate(phase, union)[np.searchsorted(union, periods)]
    return evaluate(phase, phase_periods), at_group, raw, precise, 1./q[-1], 1./q[-2]


def rms(a, axis=None):
    return np.sqrt(np.mean(a*a, axis=axis))


def stats(delta, group):
    x = delta*1000.
    abs_x = np.abs(x)
    col = np.unravel_index(abs_x.argmax(), x.shape)[-1]
    return dict(bias=float(x.mean()), mae=float(abs_x.mean()), rmse=float(rms(x)),
                p95=float(np.percentile(abs_x, 95)), maximum=float(abs_x.max()),
                at_s=float(group.periods[col]), max_sigma=float(np.max(np.abs(delta/group.sigma))))


def summarize(obs, seeds, search, c, u, raw, precise, coarse, stencil):
    def score(phase, group):
        return joint_wrms(phase, np.isfinite(phase), group, np.isfinite(group), obs)

    ref = u["ref"]
    n = len(seeds)
    out = dict(models=len(ref), slots=ref.size, units="m/s", periods_s=obs.group_periods.tolist())
    checks = dict(**u, stencil=stencil, previous=coarse, truncation=precise[:, 0])
    out["errors"] = {k: stats(v-ref, obs.group) for k, v in checks.items() if k != "ref"}
    out["errors"]["roots"] = stats(raw[:, 0]-precise[:, 0], obs.group)
    out["same_models"] = {a+"_"+b: stats(u[a]-u[b], obs.group)
                          for a, b in combinations(ARMS, 2) if a in u and b in u}
    out["phase_max"] = {k: float(1000.*np.max(np.abs(v-c["ref"]))) for k, v in c.items() if k != "ref"}
    out["sweep"] = [dict(dt=float(h), raw=float(1000.*rms(a-ref)), precise=float(1000.*rms(b-ref)),
                         roots=float(1000.*rms(a-b)))
                    for h, a, b in zip(STEPS, raw.transpose(1, 0, 2), precise.transpose(1, 0, 2))]
    out["by_period"] = {}
    for name, values in (("disba", u["disba"]), ("precise", precise[:, 0]), ("cuda", u.get("cuda")),
                         ("cpu", u["cpu"])):
        if values is None:
            continue
        x = 1000.*(values-ref)
        out["by_period"][name] = dict(mean=x.mean(0).tolist(), rmse=rms(x, 0).tolist(),
                                      maximum=np.max(np.abs(x), axis=0).tolist())

    ref_joint, _, ref_group = score(c["ref"], ref)
    out["scores"] = {}
    for method in ARMS:
        if method not in u:
            continue
        joint, _, group = score(c["ref"], u[method])
        phase_only = score(c[method], ref)[0]
        out["scores"][method] = dict(mean_joint_group_only=float(np.mean(joint-ref_joint)),
                                     lower_joint_group_only=int(np.sum(joint < ref_joint)),
                                     max_group=float(np.max(abs(group-ref_group))),
                                     max_joint_group_only=float(np.max(abs(joint-ref_joint))),
                                     max_joint_phase_only=float(np.max(abs(phase_only-ref_joint))),
                                     rms_joint_group_only=float(rms(joint-ref_joint)))

    out["sources"], winners = {}, {}
    stock_joint, _, stock_group = score(c["ref"], u["disba"])
    for i, method in enumerate(ARMS):
        rows = slice(i*n, (i+1)*n)
        winner = int(ref_joint[rows].argmin())
        index = winners[method] = i*n+winner
        block = dict(best_seed=int(seeds[winner]), search_seed=int(seeds[search[i].argmin()]),
                     stock_seed=int(seeds[stock_joint[rows].argmin()]), joint=float(ref_joint[index]),
                     joint_stock_group=float(stock_joint[index]), group=float(ref_group[index]),
                     group_stock=float(stock_group[index]), search_joint=float(search[i, winner]),
                     stock_error=stats(u["disba"][rows]-ref[rows], obs.group),
                     best_stock_error=stats(u["disba"][index]-ref[index], obs.group),
                     max_joint_change=float(np.max(abs(stock_joint[rows]-ref_joint[rows]))),
                     ranking_changes=int(np.sum(np.argsort(stock_joint[rows]) != np.argsort(ref_joint[rows]))))
        if method in u:
            recomputed = score(c[method], u[method])[0][rows]
            block["max_repeat_joint"] = float(np.max(abs(recomputed-search[i])))
        out["sources"][method] = block
    out["models_compared"] = {}
    per_source = ref.reshape(len(ARMS), n, -1)
    for a, b in combinations(ARMS, 2):
        delta = ref[winners[a]] - ref[winners[b]]
        paired = per_source[ARMS.index(a)] - per_source[ARMS.index(b)]
        out["models_compared"][a+"_"+b] = dict(best=stats(delta, obs.group), paired=stats(paired, obs.group),
                                               paired_rmse=(1000.*rms(paired, axis=0)).tolist())
    out["ranking"] = {}
    for name, score_array in (("reference", ref_joint), ("disba_group", stock_joint)):
        index = score_array.argmin()
        out["ranking"][name] = dict(source=ARMS[index//n], seed=int(seeds[index % n]))
    i, j = np.triu_indices(len(ref), 1)
    out["ranking"]["pair_flips"] = int(np.sum((ref_joint[i]-ref_joint[j])*(stock_joint[i]-stock_joint[j]) < 0))
    return out


def run(args):
    torch.set_num_threads(1)
    obs, bounds, theta, search, seeds, kernel = load_batch(args)
    digest = sha256(theta.tobytes()+bounds.tobytes()+obs.fingerprint().encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.cuda_only:
        phase, group = guided_curves(obs, bounds, theta, args.native_dir, "cuda")
        _, stencil = guided_curves(obs, bounds, theta, args.native_dir, "cuda", cuda_group_analytic=False)
        np.savez(args.output/"cuda.npz", fingerprint=digest, phase=phase, group=group, stencil=stencil)
        print(f"CUDA checked {group.size} values per method")
        return

    import disba
    from disba._cps import _surf96
    if sha256(Path(_surf96.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != kernel:
        raise ValueError("disba kernel differs from the benchmark")
    c, u = {}, {}
    models = full_layers(theta, shen.PRIOR, bounds=bounds)
    options = dict(prior=shen.PRIOR, native_dir=args.native_dir)
    roots = PhysicalForward(obs.periods, **options).solve(models)
    c["ref"] = roots["c"][:, measurement_columns(obs.periods, obs.phase)]
    check = PackedGroupVelocity(obs.group_periods, analytic=False, polish=False, **options).solve(
        models, roots["c"][:, measurement_columns(obs.periods, obs.group)])
    if not roots["valid"].all() or not check["group_valid"].all():
        raise RuntimeError("incomplete unhinted reference")
    c["cpu"], u["cpu"] = guided_curves(obs, bounds, theta, args.native_dir, "cpu")
    if args.cuda_results:
        with np.load(args.cuda_results) as gpu:
            if gpu["fingerprint"].item() != digest:
                raise ValueError("CUDA and CPU inputs differ")
            c["cuda"], u["cuda"], u["cuda_stencil"] = gpu["phase"], gpu["group"], gpu["stencil"]
    direct = [stock_curves(p, obs.phase.periods, obs.group_periods)
              for p in np.ascontiguousarray(models.transpose(0, 2, 1))]
    c["disba"], at_group, raw, precise, u["ref"], coarse = map(np.stack, zip(*direct))
    u["disba"] = raw[:, 0]
    u["polished_disba_phase"] = PackedGroupVelocity(obs.group_periods, **options).solve(models, at_group)["u"]
    np.testing.assert_allclose(coarse, u["ref"], rtol=0., atol=1.e-8)
    report = summarize(obs, seeds, search, c, u, raw, precise, coarse, check["u"])
    report.update(site=args.site, disba_version=disba.__version__)
    if any(row.get("max_repeat_joint", 0.) > 1.e-6 for row in report["sources"].values()):
        raise RuntimeError("saved search WRMS cannot be reproduced on the supplied grid and kernels")
    np.savez(args.output/"curves.npz", seeds=seeds, sources=ARMS, periods=obs.group_periods, steps=STEPS,
             raw=raw, precise=precise, stencil=check["u"], coarse=coarse,
             reference_joint=joint_wrms(c["ref"], np.isfinite(c["ref"]), u["ref"], np.isfinite(u["ref"]), obs)[0],
             **u)
    write_json(args.output/"summary.json", report)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--site", default="112_29")
    for arm in ARMS:
        parser.add_argument("--"+arm, type=Path, required=True, help="directory with batch-000.npz and JSON")
    parser.add_argument("--native-dir", type=Path, default=Path("build/native"))
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda-only", action="store_true")
    mode.add_argument("--cuda-results", type=Path)
    run(parser.parse_args())
