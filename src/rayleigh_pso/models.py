"""Dong's 13-parameter continental profile on the reference elastic grid."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

from . import shen

DEPTH = np.arange(0.0, 150.5, 0.5)
N_PARAMETERS = 13
PARAMETERS = ("sed_top_vs", "sed_thickness", "sed_bottom_vs", "crust_thickness",
              "crust_1", "crust_2", "crust_3", "crust_4",
              "mantle_1", "mantle_2", "mantle_3", "mantle_4", "mantle_5")
DONG_BOUNDS = np.loadtxt(Path(__file__).parent / "data" / "dong_bounds.csv", delimiter=",")
CONTINENTAL_BOUNDS = DONG_BOUNDS.copy()
CONTINENTAL_BOUNDS[:4] = [[0.8, 2.0], [0.25, 10.0], [1.5, 3.7], [25.0, 75.0]]
DEFAULT_PRIOR = "continental"
BOUNDS = {"continental": CONTINENTAL_BOUNDS, "dong": DONG_BOUNDS, shen.PRIOR: shen.BOUNDS}


def physical_parameters(theta, prior=DEFAULT_PRIOR, *, bounds=None):
    theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    box = BOUNDS[prior] if bounds is None else np.asarray(bounds, dtype=np.float64)
    if box.shape != BOUNDS[prior].shape:
        raise ValueError("the bounds shape does not match the model prior")
    if theta.ndim != 2 or theta.shape[1] != len(box):
        raise ValueError(f"theta must have shape [batch,{len(box)}]")
    if not np.all(np.isfinite(theta) & (theta >= 0) & (theta <= 1)):
        raise ValueError("theta must be finite and in the unit hypercube")
    return box[:, 0] + theta * (box[:, 1] - box[:, 0])


@lru_cache(maxsize=4)
def _basis(ncoef, spline_samples=60):
    knots = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, ncoef - 2), [1.0] * 3]
    return BSpline(knots, np.eye(ncoef), 3)(np.linspace(0, 1, spline_samples))


def _region(values, fraction):
    q = np.clip(fraction, 0, 1) * (values.shape[1] - 1)
    idx = np.minimum(q.astype(int), values.shape[1] - 2)
    lo = np.take_along_axis(values, idx, axis=1)
    hi = np.take_along_axis(values, idx + 1, axis=1)
    return lo + (q - idx) * (hi - lo)


def spline_regions(p, samples):
    """Sample the two splines including their shared boundary values."""
    crust = p[:, 4:8] @ _basis(4, samples).T
    mantle = p[:, 8:] @ _basis(5, samples).T
    crust[:, 0] = p[:, 2]
    mantle[:, 0] = crust[:, -1]
    return crust, mantle


def _profile(p, depth, spline_samples=60):
    # Reproduce Dong's 60-point-per-spline linear resampling, including transitions
    # from the sediment endpoint and crust endpoint to the next sampled coefficient.
    z = np.asarray(depth, dtype=float)
    if z.ndim != 1 or not np.isfinite(z).all() or (z < 0).any() or (z > 150).any():
        raise ValueError("depth must be a finite vector on [0,150] km")
    top, sediment, bottom, crust = (p[:, i, None] for i in range(4))
    moho = sediment + crust
    crust_samples, mantle_samples = spline_regions(p, spline_samples)
    sed = top + (bottom - top) * (z / sediment)
    cryst = _region(crust_samples, (z - sediment) / crust)
    mantle = _region(mantle_samples, (z - moho) / (150 - moho))
    return np.where(z <= sediment, sed, np.where(z <= moho, cryst, mantle))


def profile(theta, depth=DEPTH, prior=DEFAULT_PRIOR):
    """Evaluate Vs at depths in km; output [batch, depth]."""
    p = physical_parameters(theta, prior)
    return shen.profile(p, depth) if prior == shen.PRIOR else _profile(p, depth)


def elastic_properties(vs, depth):
    """Dong et al.'s depth-dependent Brocher/upper-mantle closure, in km/s and g/cm³."""
    v = np.asarray(vs)
    vp = 0.9409 + v * (2.0947 + v * (-0.8206 + v * (0.2683 - 0.0251 * v)))
    rho = 1.22679 + v * (1.53201 + v * (-0.83668 + v * (0.20673 - 0.01656 * v)))
    upper = np.asarray(depth) < 120.0
    return np.where(upper, vp, 1.789 * v), np.where(upper, rho, 3.42 + (v - 4.5) / 4.5)


def _full_layers(p, spline_samples=60):
    vs = _profile(p, DEPTH, spline_samples)
    vp, rho = elastic_properties(vs, DEPTH)
    h = np.full_like(vs, 0.5)
    h[:, -1] = 0.0
    return np.stack((h, vp, vs, rho), axis=2)


def full_layers(theta, prior=DEFAULT_PRIOR, *, spline_samples=60, bounds=None):
    """Layer thickness, Vp, Vs and density with a terminal elastic half-space."""
    if prior == shen.PRIOR:
        return shen.layers(physical_parameters(theta, prior, bounds=bounds))
    if spline_samples not in (30, 60):
        raise ValueError('Dong splines support 30 (published GRU demo) or 60 (common physical model) samples')
    return _full_layers(physical_parameters(theta, prior, bounds=bounds), spline_samples)
