#!/Users/yusong/miniforge3/bin/python
"""Compute Rayleigh dispersion from the published Shen Vs profile at 112°E, 29°N."""

import argparse
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from rayleigh_pso import shen
from rayleigh_pso.forward import PackedGroupVelocity, PhysicalForward


def stack_from_release(depth, vs, *, moho_search=(15., 70.)):
    """Keep each published sample constant over its nearest-depth cell."""
    mid = .5 * (depth[:-1] + depth[1:])
    gradient = np.diff(vs) / np.diff(depth)
    jumps = []
    for lower, upper in ((0., 10.), moho_search):
        candidates = (mid >= lower) & (mid <= upper)
        jumps.append(float(mid[np.argmax(np.where(candidates, gradient, -np.inf))]))
    sediment_base, moho = jumps
    boundaries = np.r_[depth[0], mid, shen.MAX_DEPTH]
    v = np.r_[vs, vs[-1]]
    if len(v) < shen.LAYER_COUNT:
        boundaries = np.insert(boundaries, -1, depth[-1])
        v = np.insert(v, -1, vs[-1])
    h = np.r_[np.diff(boundaries), 0.]
    z = np.r_[.5 * (boundaries[:-1] + boundaries[1:]), shen.MAX_DEPTH]
    vp, rho = shen.elastic_properties(v, z, z < sediment_base, z >= moho)
    return np.column_stack((h, vp, v, rho))[None, ...], sediment_base, moho


def main(inputs, native_dir):
    from disba import PhaseDispersion

    manifest = json.loads((inputs / "source.json").read_text())
    source = inputs / ("shen-" + Path(manifest["model_member"]).name)
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != manifest["model_sha256"]:
        raise ValueError("the local Shen profile does not match the verified author release")
    depth, vs, _ = np.loadtxt(source).T
    with np.load(inputs / "observation.npz", allow_pickle=False) as obs:
        phase_periods, group_periods = obs["phase_periods"], obs["group_periods"]
        phase_observed, phase_sigma = obs["phase_observed"], obs["phase_sigma"]
        group_observed, group_sigma = obs["group_observed"], obs["group_sigma"]
    model, sediment_base, moho = stack_from_release(depth, vs)
    periods = np.union1d(phase_periods, group_periods)
    columns = np.searchsorted(periods, group_periods)
    stock = PhaseDispersion(*np.ascontiguousarray(model[0].T), algorithm="dunkin", dc=.005)
    root = stock(periods, mode=0, wave="rayleigh")
    np.testing.assert_array_equal(root.period, periods)
    if not np.all((0. < root.velocity) & (root.velocity < model[0, -1, 2])):
        raise ValueError("stock disba did not return a complete set of trapped fundamental roots")
    options = dict(native_dir=native_dir, prior=shen.PRIOR, workers=1)
    solve_group = PackedGroupVelocity(group_periods, **options)
    group = solve_group.solve(model, root.velocity[None, columns])
    if not group["group_valid"].all():
        raise ValueError("the fixed group solver did not return every Shen prediction")
    phase_km_s = root.velocity[np.searchsorted(periods, phase_periods)]
    group_km_s = group["u"][0]

    # Check the implicit derivative against finite differences of
    # independently solved, tightly refined phase roots.
    step = .0005
    plus, minus = group_periods * np.exp(step), group_periods * np.exp(-step)
    dense = np.unique(np.r_[periods, plus, minus])
    physical = PhysicalForward(dense, **options).solve(model)
    if not physical["valid"].all():
        raise ValueError("incomplete phase roots in the dispersion check")
    c = physical["c"][0]
    c_mid = c[np.searchsorted(dense, periods)]
    slope = (np.log(c[np.searchsorted(dense, plus)]) - np.log(c[np.searchsorted(dense, minus)])) / (2.*step)
    u_fd = c_mid[columns] / (1. + slope)
    np.testing.assert_allclose(root.velocity, c_mid, rtol=0., atol=3e-6)
    np.testing.assert_allclose(group_km_s, u_fd, rtol=0., atol=1e-5)
    phase_residual = (phase_km_s - phase_observed) / phase_sigma
    group_residual = (group_km_s - group_observed) / group_sigma
    stock_source = Path(import_module("disba._cps._surf96").__file__)
    record = dict(
        source=source.name, source_sha256=digest, doi=manifest["doi"],
        depth_discretization="Nearest-depth cells centered on the published Vs sample depths; terminal Vs extended "
                             "from 199 km to 200 km and into the half-space.",
        interface_estimator="Midpoint of the steepest Vs rise at 0–10 km and 15–70 km, used for elastic closure.",
        sediment_base_km=sediment_base, moho_km=moho,
        elastic_closure="Shen land-model Vp and density relations used in the joint inversion.",
        phase_solver="stock disba Dunkin, mode=0, dc=0.005 km/s",
        stock_disba_version=version("disba"),
        stock_disba_source_sha256=sha256(stock_source.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        group_solver="implicit derivative at a verified, polished phase root",
        phase_max_abs_check_km_s=float(np.max(np.abs(root.velocity - c_mid))),
        group_max_abs_check_km_s=float(np.max(np.abs(group_km_s - u_fd))),
        phase_wrms=float(np.sqrt(np.mean(phase_residual**2))),
        group_wrms=float(np.sqrt(np.mean(group_residual**2))),
        joint_wrms=float(np.sqrt(np.mean(np.r_[phase_residual, group_residual]**2))))
    np.savez_compressed(inputs / "shen-prediction.npz", phase_periods=phase_periods, group_periods=group_periods,
                        phase_km_s=phase_km_s, group_km_s=group_km_s, elastic_layers=model[0])
    (inputs / "shen-prediction.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.run_dir / "inputs", args.native_dir)
