"""Land model of Shen et al. (2016, GJI, doi:10.1093/gji/ggw175)."""

import numpy as np
from scipy.interpolate import PPoly


PRIOR = "shen2016"
MAX_DEPTH = 200.
LAYER_COUNT = 401
PARAMETERS = ("sed_top_vs", "sed_thickness", "sed_bottom_vs", "crust_thickness",
              *(f"crust_{i}" for i in range(1, 6)), *(f"mantle_{i}" for i in range(1, 6)))
# A broad South China box for experiments without the authors' site-specific
# Zhou et al. starting profile. The released 2016 posterior is held out.
BOUNDS = np.array([
    [.8, 2.6], [0., 6.], [1.4, 3.7], [20., 55.],
    [2.4, 3.8], [2.5, 4.05], [2.7, 4.25], [2.85, 4.45], [3., 4.5],
    *[[3.55, 4.9]] * 5,
])

_KNOTS = [0.] * 4 + [.5] + [1.] * 4
# Power basis on [0, .5] and [.5, 1], in descending degree.
_SPLINE = np.stack([PPoly.from_spline((_KNOTS, row, 3)).c[:, 3:5].T
                    for row in np.eye(5)], axis=-1)
_ROW = np.arange(LAYER_COUNT)[None, :]

# Continental ak135-f mantle values (depth, Vs and density) and the
# Hacker–Abers scaling of 0.01 g/cm³ per 1% shear-speed perturbation.
_AK_DEPTH = [35., 77.5, 120., 165., 210.]
_AK_VS = [4.48, 4.49, 4.50, 4.509, 4.5184]
_AK_RHO = [3.32, 3.345, 3.4268, 3.3711, 3.3243]


def _spline(coef, t):
    t = np.clip(t, 0., 1.)
    a, b, c, d = (coef @ _SPLINE[0].T)[:, :, None].transpose(1, 0, 2)
    left = ((a*t + b)*t + c)*t + d
    x = t - .5
    a, b, c, d = (coef @ _SPLINE[1].T)[:, :, None].transpose(1, 0, 2)
    right = ((a*x + b)*x + c)*x + d
    return np.where(t <= .5, left, right)


def regional_bounds(bounds):
    """Copy and validate a site-specific Shen search box in parameter order."""
    bounds = np.array(bounds, dtype=np.float64, copy=True, order="C")
    if (bounds.shape != BOUNDS.shape or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("Shen bounds must give finite, increasing limits for all 14 parameters")
    if (bounds[1, 0] < 0. or bounds[3, 0] <= 0.
            or bounds[[1, 3], 1].sum() > MAX_DEPTH - .5
            or np.any(bounds[[0, 2, *range(4, len(PARAMETERS))], 0] <= 0.)):
        raise ValueError("Shen bounds must permit positive elastic layers above the half-space")
    return bounds


def admissible(theta, bounds=BOUNDS):
    """Check the normalized box, both positive jumps and exact crust monotonicity."""
    theta = np.atleast_2d(theta)
    inside = np.all((theta >= 0.) & (theta <= 1.), axis=1)
    p = bounds[:, 0] + theta * (bounds[:, 1] - bounds[:, 0])
    jumps = ((p[:, 4] > p[:, 2]) | (p[:, 1] == 0.)) & (p[:, 9] > p[:, 8])
    # A cubic's derivative is quadratic. Check both endpoints and the
    # interior minimum on each knot interval.
    a, b, c = np.einsum("ki,sdi->dks", p[:, 4:9], _SPLINE[:, :3, :])
    vertex = np.divide(-b, 3.*a, out=np.zeros_like(a), where=a > 0.)
    vertex = np.clip(vertex, 0., .5)
    slopes = np.minimum(c, (.75*a + b) + c)
    slopes = np.minimum(slopes, (3.*a*vertex + 2.*b)*vertex + c)
    return inside & jumps & np.all(slopes >= -1e-12, axis=1)


def initial_positions(rng, size, bounds=BOUNDS):
    """Draw a uniform swarm from the admissible part of the box."""
    result = np.empty((size, len(PARAMETERS)))
    filled = 0
    while filled < size:
        proposed = rng.random((max(128, 10 * (size - filled)), len(PARAMETERS)))
        keep = proposed[admissible(proposed, bounds)][:size - filled]
        result[filled:filled + len(keep)] = keep
        filled += len(keep)
    return result


def feasible_step(position, proposed, bounds=BOUNDS):
    """Shorten inadmissible PSO steps while retaining a physical solve per particle."""
    candidate = np.clip(proposed, 0., 1.)
    rows = np.flatnonzero(~admissible(candidate, bounds))
    # Near a prior boundary a proposal can point outside at any step length.
    # Opposite trial directions give boundary particles room to keep moving.
    if len(rows):
        candidate[rows] = np.clip(2.*position[rows] - candidate[rows], 0., 1.)
        rows = rows[~admissible(candidate[rows], bounds)]
    candidate[rows] = position[rows] + .5*(np.clip(proposed[rows], 0., 1.) - position[rows])
    for _ in range(5):
        rows = rows[~admissible(candidate[rows], bounds)]
        if not len(rows):
            break
        candidate[rows] = .5*(candidate[rows] + position[rows])
    rows = rows[~admissible(candidate[rows], bounds)]
    candidate[rows] = position[rows]
    return candidate


def profile(p, depth):
    """Evaluate Vs with the fitted sediment base and Moho kept discontinuous."""
    z = np.asarray(depth, dtype=np.float64)
    if ((z.ndim != 1 and (z.ndim != 2 or len(z) != len(p)))
            or not np.all(np.isfinite(z) & (z >= 0.) & (z <= MAX_DEPTH))):
        raise ValueError("depth must be finite on [0,200] km, shared or one vector per model")
    sed, crust = p[:, 1:2], p[:, 3:4]
    t_sed = z / np.where(sed > 0., sed, 1.)
    moho = sed + crust
    v_sed = p[:, 0:1] + (p[:, 2:3] - p[:, 0:1]) * t_sed
    v_crust = _spline(p[:, 4:9], (z - sed) / crust)
    v_mantle = _spline(p[:, 9:], (z - moho) / (MAX_DEPTH - moho))
    return np.where(z < sed, v_sed, np.where(z < moho, v_crust, v_mantle))


def elastic_properties(vs, depth, sediment, mantle):
    """Apply the land-model elastic closure to Vs samples in the three regions."""
    v = np.asarray(vs)
    vp_crust = .9409 + v * (2.0947 + v * (-.8206 + v * (.2683 - .0251*v)))
    rho_crust = 1.22679 + v * (1.53201 + v * (-.83668 + v * (.20673 - .01656*v)))
    v_ref = np.interp(depth, _AK_DEPTH, _AK_VS)
    rho_mantle = np.interp(depth, _AK_DEPTH, _AK_RHO) + (v - v_ref) / v_ref
    vp = np.where(sediment, 2.*v, np.where(mantle, 1.79*v, vp_crust))
    rho = np.where(mantle, rho_mantle, rho_crust)
    return vp, rho


def layers(p):
    """Discretize at roughly 0.5 km, with exact interface depths and a half-space."""
    sed, crust = p[:, 1:2], p[:, 3:4]
    moho = sed + crust
    n_sed = np.maximum(1, np.rint(2.*sed)).astype(int)
    n_crust = np.maximum(1, np.rint(2.*moho).astype(int) - n_sed)
    n_mantle = LAYER_COUNT - 1 - n_sed - n_crust
    sediment = (_ROW < n_sed) & (sed > 0.)
    mantle = _ROW >= n_sed + n_crust
    t_sed = (_ROW + .5) / n_sed
    t_crust = (_ROW + .5 - n_sed) / n_crust
    t_mantle = np.minimum(1., (_ROW + .5 - n_sed - n_crust) / n_mantle)
    h = np.where(_ROW < n_sed, sed/n_sed, np.where(mantle, (MAX_DEPTH-moho)/n_mantle, crust/n_crust))
    h[:, -1] = 0.
    v_sed = p[:, 0:1] + (p[:, 2:3] - p[:, 0:1]) * t_sed
    v_crust = _spline(p[:, 4:9], t_crust)
    v_mantle = _spline(p[:, 9:], t_mantle)
    v = np.where(sediment, v_sed, np.where(mantle, v_mantle, v_crust))
    z = moho + (MAX_DEPTH - moho) * t_mantle
    vp, rho = elastic_properties(v, z, sediment, mantle)
    return np.stack((h, vp, v, rho), axis=2)
