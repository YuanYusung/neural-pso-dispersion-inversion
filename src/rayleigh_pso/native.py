"""Build the same packed FP64 solver for CPU and CUDA."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).with_name("native_src")
DEFAULT_NATIVE_DIR = Path("build/native")
CUDA_ARCHS = (80, 120)
PACKED_FLAGS = ["-DRAYLEIGH_SMALL_LAYER=1", "-DRAYLEIGH_NORM_STRIDE=4"]


CPU_BATCH = r'''
template<bool interleaved>
int run_batch(const double *models, const double *periods, const unsigned char *requested,
              const double *center, const double *width, const double *radii, void *output,
              unsigned char *first, unsigned char *later, int batch, int layers, int count, int threads) {
    if (batch < 1 || layers != md::PackedProfile::L || count < 1 || threads < 1) return 1;
    const auto field = static_cast<std::size_t>(batch)*layers;
    const int stride = interleaved ? 4 : 1;
    auto *cells = static_cast<DisbaCell *>(output);
    #pragma omp parallel for num_threads(std::min(batch, threads)) schedule(dynamic, 8)
    for (int row=0; row<batch; ++row) {
        const auto *material = models+static_cast<std::size_t>(row)*layers*stride;
        const auto slot = static_cast<std::size_t>(row)*count;
        const md::PackedProfile medium{
            {material+(interleaved ? 1 : 0), stride},
            {material+(interleaved ? 2 : field), stride},
            {material+(interleaved ? 3 : 2*field), stride},
            nullptr, nullptr, nullptr, nullptr, nullptr,
        };
        first[row] = no_window;
        std::fill_n(cells+slot, count, DisbaCell{});
        std::fill_n(later+slot, count, no_window);
        solve_disba_row(medium, periods, requested+slot, center+slot, width+slot, count,
                        cells+slot, first+row, later+slot, radii ? radii+slot : nullptr);
    }
    return 0;
}
}  // namespace

extern "C" int run_guided_cpu(const double *models, const double *periods, const unsigned char *requested,
                               const double *center, const double *width, const double *radii, void *output,
                               unsigned char *first, unsigned char *later, int batch, int layers, int count, int threads) {
    return run_batch<false>(models, periods, requested, center, width, radii, output,
                            first, later, batch, layers, count, threads);
}

extern "C" int run_guided_cpu_interleaved(const double *models, const double *periods,
                                           const unsigned char *requested, const double *center,
                                           const double *width, const double *radii, void *output,
                                           unsigned char *first, unsigned char *later,
                                           int batch, int layers, int count, int threads) {
    return run_batch<true>(models, periods, requested, center, width, radii, output,
                           first, later, batch, layers, count, threads);
}
'''


def library_name(backend, arch=None):
    if backend == "cpu" and arch is None:
        return "guided_cpu.so"
    if backend == "cuda" and arch in CUDA_ARCHS:
        return f"guided_sm{arch}.so"
    raise ValueError("use backend cpu without an architecture, or cuda with architecture 80 or 120")


def cpu_translation_unit(work):
    """Use the archived ordered scan and enable the small-layer CPU evaluator."""
    source = (SOURCE / "guided_tiled.cu").read_text()
    rows, marker, _ = source.partition("__global__ void guided_packed(")
    if not marker or "static_assert(sizeof(DisbaCell) == 24);" not in rows:
        raise RuntimeError("the packed solver layout changed")
    for filename in ("profile_eval.cuh", "disba_scan_packed.cuh"):
        header = (SOURCE / filename).read_text().replace("#include <cuda_runtime.h>\n", "")
        for qualifier in ("__device__ ", "__host__ "):
            header = header.replace(qualifier, "")
        if filename == "profile_eval.cuh":
            include = '#include "common/physics.hpp"'
            branch = "if (MD_FABS(p_arg) <= .5625 && MD_FABS(q_arg) <= .5625) {"
            if header.count(include) != 1 or header.count(branch) != 1:
                raise RuntimeError("the packed small-layer evaluator changed")
            header = header.replace(include, include + '\n#include "packed_cpu_series.hpp"')
            header = header.replace(
                branch,
                branch + "\n#if defined(__AVX__) && defined(__FMA__)\n"
                "            return rayleigh_cpu::small_layer_products(p2, q2, p_arg, q_arg);\n"
                "#endif",
            )
        (work / filename).write_text(header.replace("__forceinline__ ", "inline "))
    unit = work / "guided_cpu.cpp"
    unit.write_text("#include <cstddef>\n" + rows.replace("__device__ ", "") + CPU_BATCH)
    return unit


def build_native(backend="cpu", *, native_dir=DEFAULT_NATIVE_DIR, arch=None, cxx=None, nvcc=None):
    """Compile a host-local shared library and return its absolute path."""
    destination = Path(native_dir).resolve() / library_name(backend, arch)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".compile-", dir=destination.parent) as directory:
        work = Path(directory)
        if backend == "cpu":
            compiler = cxx or os.environ.get("CXX") or "g++"
            flags = ["-march=native", "-ffp-contract=off", "-fno-math-errno", "-fopenmp", "-fPIC"]
            unit = cpu_translation_unit(work)
        else:
            compiler = nvcc or os.environ.get("NVCC") or "nvcc"
            flags = [f"-arch=sm_{arch}", "-Xcompiler=-fPIC", "--expt-relaxed-constexpr", "--fmad=false",
                     "--cudart=static"]
            unit = SOURCE / "guided_tiled.cu"
        binary = work / destination.name
        subprocess.run([compiler, "-std=c++17", "-O3", "-shared", *flags, *PACKED_FLAGS,
                        "-I", str(SOURCE), str(unit), "-o", str(binary)],
                       env={**os.environ, "TMPDIR": str(work)}, check=True)
        binary.replace(destination)
    return destination
