"""Make fixed-seed synthetic observations and proposals from the reference curves."""

import argparse
import json
from pathlib import Path

import numpy as np


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    with np.load(Path(__file__).with_name("reference_curves.npz"), allow_pickle=False) as data:
        periods, cases, clean, truths = (data[key] for key in ("periods", "cases", "clean", "theta"))
    sigma = np.full_like(periods, .03)
    seeds = {"monotone": 711, "lvz": 719, "soft": 727}
    for site, phase, theta in zip(cases, clean, truths):
        rng = np.random.default_rng(seeds[site])
        observed = phase + sigma * rng.standard_normal(len(periods))
        np.savez_compressed(output / f"{site}.npz", periods=periods, observed=observed,
                            sigma=sigma, clean=phase, truth_theta=theta)

    rng = np.random.default_rng(2025)
    lvz = truths[list(cases).index("lvz")]
    proposals = np.clip(lvz + np.cumsum(rng.normal(0., .015, size=(8, 16, lvz.size)), axis=0), 0., 1.)
    np.savez_compressed(output / "proposals.npz", periods=periods, theta=proposals)
    manifest = [dict(site=site, input=f"{site}.npz") for site in ("monotone", "soft", "lvz")]
    (output / "sites.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/example-inputs"))
    prepare(parser.parse_args().output)
