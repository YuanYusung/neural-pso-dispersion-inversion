"""Command-line entry points for packing kernels, forward modeling and inversion."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from .forward import GuidedForward, REPLAY_MODES
from .inversion import (DEFAULT_ITERATIONS, DEFAULT_PARTICLES, DEFAULT_SEED, Observation, invert,
                        invert_route, write_json)
from .models import BOUNDS, DEFAULT_PRIOR, N_PARAMETERS
from .native import CUDA_ARCHS, DEFAULT_NATIVE_DIR, build_native


def forward_options(parser):
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR,
                        help="directory containing the built native libraries")
    parser.add_argument("--workers", type=int, default=8, help="OpenMP workers for CPU solves")
    parser.add_argument("--cuda-threads", type=int, choices=(8, 16, 32, 64), default=16,
                        help="threads per block for CUDA solves")
    parser.add_argument("--prior", choices=BOUNDS, default=DEFAULT_PRIOR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--checkpoint", type=Path, help="load a guide with the same solver period grid")
    parser.add_argument("--replay", choices=REPLAY_MODES,
                        help="enable Local replay or both guides (default: inherit checkpoint mode or off)")
    parser.add_argument("--frozen", action="store_true", help="use stored guidance without training or replay writes")
    parser.add_argument("--output", type=Path, required=True, help="new result directory")


def run_forward(input_path, output, options):
    with np.load(input_path, allow_pickle=False) as data:
        periods, theta = data["periods"], data["theta"]
    if theta.ndim == 2:
        theta = theta[None, :, :]
    if theta.ndim != 3 or theta.shape[-1] != N_PARAMETERS or min(theta.shape) < 1:
        raise ValueError("theta must have shape [batch, 13] or [batches, batch, 13]")
    if not np.all(np.isfinite(theta) & (theta >= 0.) & (theta <= 1.)):
        raise ValueError("theta must be finite and in the unit hypercube")
    solver = GuidedForward(periods, **options)
    output.mkdir(parents=True, exist_ok=False)
    initial = solver.guide.fingerprint()
    started = perf_counter()
    results = [solver.solve(batch) for batch in theta]
    begin = perf_counter()
    training = solver.finish()
    results[-1]["training_s"] += perf_counter() - begin
    wall_s = perf_counter() - started
    arrays = {key: np.stack([step[key] for step in results]) for key in results[0]}
    np.savez_compressed(output / "forward.npz", periods=solver.periods, **arrays)
    solver.save_checkpoint(output / "guide_after.pt")
    summary = dict(batches=len(theta), models=theta.shape[0] * theta.shape[1], backend=solver.backend,
                   threads=solver.threads, prior=solver.prior, seed=options["seed"], wall_s=wall_s,
                   kernel_sha256=solver.kernel_sha256, weights_before=initial,
                   weights_after=solver.guide.fingerprint(), optimizer_steps_total=solver.guide.steps,
                   training=training, equation_evaluations=int(arrays["n_eval"].sum()),
                   fallback_slots=int(arrays["fallback_slots"].sum()), window_slots=int(arrays["window_slots"].sum()),
                   global_window_slots=int(arrays["global_window_slots"].sum()), transfer=solver.transfer_status(),
                   forward_s=float(arrays["forward_s"].sum()), kernel_s=float(arrays["kernel_s"].sum()),
                   layer_s=float(arrays["layer_s"].sum()), training_s=float(arrays["training_s"].sum()))
    write_json(output / "summary.json", summary)
    print(f"{summary['models']} models, {summary['equation_evaluations']} equation evaluations, {wall_s:.3f}s")


def route_inputs(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or any(
        not isinstance(record, dict) or not isinstance(record.get("site"), str)
        or not isinstance(record.get("input"), str) or not record["input"]
        for record in records
    ):
        raise ValueError("a route manifest must be an array of objects with site and input strings")
    return [(record["site"], Observation.load(path.parent / record["input"])) for record in records]


def _print_cell(site, summary):
    print(f"{site} WRMS {summary['best_wrms']:.6g}, {summary['equation_evaluations']} equation evaluations, "
          f"{summary['wall_s']:.3f}s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="compile a local native solver")
    build.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    build.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR)
    build.add_argument("--arch", type=int, choices=CUDA_ARCHS, help="required CUDA architecture")
    build.add_argument("--cxx", help="CPU C++ compiler path (defaults to CXX or g++)")
    build.add_argument("--nvcc", help="CUDA compiler path (defaults to NVCC or nvcc)")
    forward = commands.add_parser("forward", help="solve a sequence of model batches with online guidance")
    forward.add_argument("--input", type=Path, required=True, help="NPZ with periods and theta")
    single = commands.add_parser("invert", help="invert one observation using global-best PSO")
    single.add_argument("--input", type=Path, required=True, help="NPZ with periods, observed and sigma")
    route = commands.add_parser("route", help="invert grid cells with a shared online guide")
    route.add_argument("--manifest", type=Path, required=True, help="JSON array of site IDs and observation paths")
    route.add_argument("--order", choices=("dispersion", "input"), default="dispersion")
    for command in (forward, single, route):
        forward_options(command)
    for command in (single, route):
        command.add_argument("--particles", type=int, default=DEFAULT_PARTICLES)
        command.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    args = parser.parse_args(argv)

    try:
        if args.command == "build":
            print(build_native(args.backend, native_dir=args.native_dir, arch=args.arch, cxx=args.cxx, nvcc=args.nvcc))
            return
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        options = {key: getattr(args, key) for key in
                   ("backend", "native_dir", "workers", "cuda_threads", "prior", "seed", "checkpoint", "replay",
                    "frozen")}
        if args.command == "forward":
            run_forward(args.input, args.output, options)
        elif args.command == "invert":
            obs = Observation.load(args.input)
            solver = GuidedForward(obs.periods, **options)
            result = invert(solver, obs, particles=args.particles, iterations=args.iterations,
                            seed=args.seed, output=args.output)
            _print_cell(args.input.stem, result.summary)
        else:
            invert_route(route_inputs(args.manifest), args.output, order=args.order, particles=args.particles,
                         iterations=args.iterations, on_cell=_print_cell, **options)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"rayleigh-pso: {exc}\n")


if __name__ == "__main__":
    main()
