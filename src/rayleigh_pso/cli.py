"""Command-line entry points for packing kernels, forward modeling and inversion."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from .forward import GuidedForward, REPLAY_MODES, TRAINING_POLICY
from .guide import DEFAULT_GUIDE_ARCHITECTURE
from .inversion import (DEFAULT_ITERATIONS, DEFAULT_PARTICLES, DEFAULT_SEED, FORWARD_TIMES,
                        JointObservation, Observation, invert, invert_route, write_json)
from .models import BOUNDS, DEFAULT_PRIOR
from .native import CUDA_ARCHS, DEFAULT_NATIVE_DIR, build_native


def forward_options(parser):
    # Keep explicit invocations of the current configuration working.
    parser.add_argument("--guide-architecture", choices=(DEFAULT_GUIDE_ARCHITECTURE,), help=argparse.SUPPRESS)
    parser.add_argument("--training-policy", choices=(TRAINING_POLICY,), help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR,
                        help="directory containing the built native libraries")
    parser.add_argument("--workers", type=int, default=8, help="OpenMP workers for CPU solves")
    parser.add_argument("--torch-threads", type=int, default=1, help="PyTorch CPU threads for neural guidance")
    parser.add_argument("--cuda-threads", type=int, choices=(8, 16, 32, 64), default=16,
                        help="threads per block for CUDA solves")
    parser.add_argument("--cuda-resident", action="store_true",
                        help="keep model packing, physical solving, guides and PSO on CUDA")
    parser.add_argument("--prior", choices=BOUNDS, default=DEFAULT_PRIOR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--checkpoint", type=Path, help="load a guide with the same solver period grid")
    parser.add_argument("--replay", choices=REPLAY_MODES,
                        help="use both guides by default, or inherit the saved replay mode")
    parser.add_argument("--frozen", action="store_true", help="use stored guidance without training or replay writes")
    parser.add_argument("--output", type=Path, required=True, help="new result directory")


def run_forward(input_path, output, options):
    with np.load(input_path, allow_pickle=False) as data:
        periods, theta = data["periods"], data["theta"]
        group_periods = data["group_periods"] if "group_periods" in data else None
    if theta.ndim == 2:
        theta = theta[None, :, :]
    parameters = len(BOUNDS[options["prior"]])
    if theta.ndim != 3 or theta.shape[-1] != parameters or min(theta.shape) < 1:
        raise ValueError(f"theta must have shape [batch, {parameters}] or [batches, batch, {parameters}]")
    if not np.all(np.isfinite(theta) & (theta >= 0.) & (theta <= 1.)):
        raise ValueError("theta must be finite and in the unit hypercube")
    solver = GuidedForward(periods, group_periods=group_periods, **options)
    solver.reset_history(iterations=len(theta))
    output.mkdir(parents=True, exist_ok=False)
    initial = solver.guide.fingerprint()
    started = perf_counter()
    results = [solver.solve(batch) for batch in theta]
    begin = perf_counter()
    training = solver.finish()
    results[-1]["training_s"] += perf_counter() - begin
    wall_s = perf_counter() - started
    arrays = {key: np.stack([step[key] for step in results]) for key in results[0]}
    if group_periods is not None:
        arrays["group_periods"] = solver.group_periods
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
    if "phase_wall_s" in arrays:
        blocks = {key: float(arrays[key].sum()) for key in ("layer_s", *FORWARD_TIMES, "training_s")}
        blocks["other_s"] = wall_s - sum(blocks.values())
        summary["wall_breakdown_s"] = blocks
    if group_periods is not None:
        summary["group_s"] = float(arrays["group_s"].sum())
        summary["group_evaluations"] = int(arrays["group_evaluations"].sum())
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
    build.add_argument("--prior", choices=BOUNDS, default=DEFAULT_PRIOR)
    build.add_argument("--arch", type=int, choices=CUDA_ARCHS, help="required CUDA architecture")
    build.add_argument("--cxx", help="CPU C++ compiler path (defaults to CXX or g++)")
    build.add_argument("--nvcc", help="CUDA compiler path (defaults to NVCC or nvcc)")
    forward = commands.add_parser("forward", help="solve a sequence of model batches with online guidance")
    forward.add_argument("--input", type=Path, required=True, help="NPZ with periods, theta and optional group_periods")
    single = commands.add_parser("invert", help="invert one observation using global-best PSO")
    single.add_argument("--input", type=Path, required=True, help="NPZ with periods, observed and sigma")
    single.add_argument("--group-input", type=Path, help="joint inversion with an additional group velocity NPZ")
    single.add_argument("--disba-phase", action="store_true", help="use stock disba phase roots with packed group velocity")
    route = commands.add_parser("route", help="invert grid cells with a shared online guide")
    route.add_argument("--manifest", type=Path, required=True, help="JSON array of site IDs and observation paths")
    route.add_argument("--order", choices=("dispersion", "input"), default="dispersion")
    for command in (forward, single, route):
        forward_options(command)
    for command in (forward, single):
        command.add_argument("--cpu-group-analytic", action=argparse.BooleanOptionalAction,
                             help="use FP64 group derivatives on CPU by default, disable for Richardson")
        command.add_argument("--cuda-group-analytic", action=argparse.BooleanOptionalAction,
                             help="use FP32 group derivatives on CUDA by default, disable for Richardson")
        command.add_argument("--cuda-guide", action=argparse.BooleanOptionalAction,
                             help="run Local Guide inference on the hybrid CUDA device by default")
        command.add_argument("--cuda-preview", action="store_true",
                             help="trade extra evaluations for throughput in efficient joint CUDA runs")
    for command in (single, route):
        command.add_argument("--particles", type=int, default=DEFAULT_PARTICLES)
        command.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    args = parser.parse_args(argv)

    try:
        if args.command == "build":
            print(build_native(args.backend, native_dir=args.native_dir, arch=args.arch, cxx=args.cxx, nvcc=args.nvcc,
                               prior=args.prior))
            return
        if args.torch_threads < 1:
            raise ValueError("--torch-threads must be positive")
        torch.set_num_threads(args.torch_threads)
        torch.set_float32_matmul_precision("highest")
        options = {key: getattr(args, key) for key in
                   ("backend", "native_dir", "workers", "cuda_threads", "prior", "seed", "checkpoint", "replay",
                    "frozen", "cuda_resident", "training_policy", "guide_architecture")}
        if args.command in ("forward", "invert"):
            options["cuda_group_analytic"] = args.cuda_group_analytic
            options["cpu_group_analytic"] = args.cpu_group_analytic
            options["cuda_guide"] = args.cuda_guide
            options["cuda_preview"] = args.cuda_preview
        if args.command == "forward":
            run_forward(args.input, args.output, options)
        elif args.command == "invert":
            obs = Observation.load(args.input)
            if args.group_input is not None:
                obs = JointObservation(obs, Observation.load(args.group_input))
            run = dict(particles=args.particles, iterations=args.iterations, seed=args.seed, output=args.output)
            if args.disba_phase:
                if (not isinstance(obs, JointObservation) or args.backend != "cpu" or args.cuda_resident
                        or args.cuda_group_analytic is not None or args.cuda_guide is not None or args.cuda_preview):
                    raise ValueError("--disba-phase requires a joint CPU inversion with --group-input")
                if (args.checkpoint is not None or args.replay is not None or args.frozen
                        or args.training_policy or args.guide_architecture):
                    raise ValueError("--disba-phase cannot use neural checkpoints, replay or training options")
                from .disba_forward import DisbaGroupForward
                with DisbaGroupForward(obs.periods, obs.group_periods, workers=args.workers,
                                       native_dir=args.native_dir, prior=args.prior,
                                       analytic=args.cpu_group_analytic is not False) as solver:
                    result = invert(solver, obs, **run)
            else:
                solver = GuidedForward.from_observation(obs, **options)
                result = invert(solver, obs, **run)
            _print_cell(args.input.stem, result.summary)
        else:
            invert_route(route_inputs(args.manifest), args.output, order=args.order, particles=args.particles,
                         iterations=args.iterations, on_cell=_print_cell, **options)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"rayleigh-pso: {exc}\n")


if __name__ == "__main__":
    main()
