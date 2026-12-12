#pragma once

#include "group_stencil.hpp"
#include "group_derivatives.cuh"
#ifdef RAYLEIGH_JOINT_FP64
#include "shen_profiles.hpp"
#endif

namespace {

constexpr int group_lanes = 8;

#ifdef RAYLEIGH_JOINT_FP64
constexpr int layer_tile_models = 32, layer_tile_layers = 16, layer_threads = 4;

// Adjacent lanes write the same depth for distinct models, matching the layout
// of the physical kernels. Build the material and its auxiliary coefficients together.
__global__ void pack_joint_shen_layers(const double *theta, const double *bounds, const double *coefficients,
                                       double *models, double *aux, int batch) {
    using namespace shen_profiles;
    __shared__ LayerGrid grids[layer_tile_models];
    const int row = blockIdx.x * layer_tile_models + threadIdx.x;
    if (threadIdx.y == 0 && row < batch) {
        grids[threadIdx.x] = LayerGrid(theta + row * parameters, bounds, coefficients);
    }
    __syncthreads();
    if (row >= batch) return;
    const int cells = batch * layers;
    const int first = blockIdx.y * layer_tile_layers;
    for (int j = first + threadIdx.y; j < first + layer_tile_layers && j < layers; j += layer_threads) {
        const auto layer = grids[threadIdx.x].layer(j);
        const int i = j * batch + row;
        models[i] = layer.vp;
        models[cells + i] = layer.vs;
        models[2*cells + i] = layer.rho;
        models[3*cells + i] = layer.thickness;
        aux[i] = 1./layer.vp;
        aux[cells + i] = 1./layer.vs;
        aux[2*cells + i] = 2.*layer.vs*layer.vs;
        aux[3*cells + i] = 1./layer.rho;
    }
}
#endif

__global__ void prepare_joint_layers(const double *models, double *aux, md::DoubleSingle *prepared, int cells) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const double vs = models[cells + i], rho = models[2*cells + i];
    const double ivp = 1./models[i], ivs = 1./vs, vs2 = 2.*vs*vs, ir = 1./rho;
    aux[i] = ivp;
    aux[cells + i] = ivs;
    aux[2*cells + i] = vs2;
    aux[3*cells + i] = ir;
#ifndef RAYLEIGH_JOINT_FP64
    prepared[i] = md::DoubleSingle(ivp);
    prepared[cells + i] = md::DoubleSingle(ivs);
    prepared[2*cells + i] = md::DoubleSingle(vs2);
    prepared[3*cells + i] = md::DoubleSingle(ir);
    prepared[4*cells + i] = md::DoubleSingle(rho);
#ifdef RAYLEIGH_SHEN_2016
    prepared[5*cells + i] = md::DoubleSingle(models[3*cells + i]);
#endif
#endif
}

template<bool shape>
__device__ double evaluate_joint(const md::CompensatedProfile &profile, double omega, double c) {
#ifdef RAYLEIGH_JOINT_FP64
    return md::evaluate_window<double, false, true, shape>(profile.exact, omega, c);
#else
    return md::evaluate_compensated<shape>(profile, omega, c);
#endif
}

__device__ double seed_sign(const md::CompensatedProfile &profile, double omega, double c, int &work) {
    ++work;
    const double coarse = md::evaluate_window<float, true, true, true>(profile.exact, float(omega), float(c));
    if (isfinite(coarse) && fabs(coarse) > .001) return coarse;
    ++work;
    return evaluate_joint<false>(profile, omega, c);
}

// Read the same ordered velocity grid as the CPU search. A warp can evaluate
// a tile concurrently because only its earliest signed interval is retained.
__global__ void seed_joint_period(const double *models, const double *aux, const md::DoubleSingle *prepared,
                                  const double *periods, double *roots, int *work, int batch,
                                  const double *centers = nullptr, const double *widths = nullptr) {
    constexpr unsigned mask = 0xffffffffu;
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = thread / 32, lane = thread % 32;
    if (row >= batch) return;
    if (!lane) {
        roots[row] = NAN;
        work[row] = 0;
    }
    if (!(periods[0] >= 6. && periods[0] <= 1000.)) return;
    const auto exact = local_profile(models, aux, batch, row);
    const int field = batch * md::WindowProfile::L;
    const md::OrderedProfile medium{{models + row, batch}, {models + field + row, batch}, exact};
    const md::CompensatedProfile profile{exact, prepared, row, batch};
    const double cutoff = medium.vs[medium.L - 1], omega = md::two_pi<double>() / periods[0];
    double floor = NAN, maximum = NAN, fa = NAN;
    int evaluations = 0;
    if (!lane) {
        floor = disba_scan::scan_floor(medium, maximum);
        if (floor > 0. && floor < maximum && floor < cutoff) {
            fa = seed_sign(profile, omega, floor, evaluations);
        }
    }
    floor = __shfl_sync(mask, floor, 0);
    maximum = __shfl_sync(mask, maximum, 0);
    fa = __shfl_sync(mask, fa, 0);
    if (!isfinite(fa) || fa == 0.) {
        if (!lane) {
            roots[row] = fa == 0. ? floor : NAN;
            work[row] = evaluations;
        }
        return;
    }
    double start = floor;
    if (centers && isfinite(centers[row]) && widths[row] > 0.) {
        // Match the CPU's eight low-side probes and require the upper
        // endpoint to have crossed. Stay on the original 5 m/s grid.
        const double width = 1.5 * widths[row];
        const double lower = floor + ::floor((centers[row] - width - floor) / disba_dc)*disba_dc;
        const double upper = fmin(maximum, centers[row] + width);
        if (lower > floor && lower < upper && upper < cutoff) {
            const double x = lane == 9 ? upper : floor + (lower-floor)*((lane+1)/9.);
            int probes = 0;
            const double value = lane < 10 ? seed_sign(profile, omega, x, probes) : NAN;
            const bool pass = isfinite(value) && value != 0. && (((value < 0.) != (fa < 0.)) == (lane == 9));
            const unsigned passed = __ballot_sync(mask, pass);
            const int repeats = __popc(__ballot_sync(mask, probes > 1));
            if (!lane) evaluations += 10 + repeats;
            if ((passed & 1023u) == 1023u) start = lower;
        }
    }
    for (double a = start; a < maximum + disba_dc; a += 32*disba_dc) {
        const double b = a + (lane + 1)*disba_dc;
        const bool active = b < cutoff && a + lane*disba_dc < maximum + disba_dc;
        int probes = 0;
        const double fb = active ? seed_sign(profile, omega, b, probes) : NAN;
        const unsigned hits = __ballot_sync(mask, active && (!isfinite(fb) || fb == 0. || (fa < 0.) != (fb < 0.)));
        const int scanned = __popc(__ballot_sync(mask, active));
        const int repeated = __popc(__ballot_sync(mask, probes > 1));
        if (!lane) evaluations += scanned + repeated;
        if (hits) {
            const int first = __ffs(hits) - 1;
            if (!lane) {
                const double lo = a + first*disba_dc, hi = a + (first+1)*disba_dc;
#ifdef RAYLEIGH_JOINT_FP64
                const auto &refinement = exact;
#else
                const auto &refinement = profile;
#endif
                const double lower = md::evaluate(refinement, omega, lo);
                const double upper = md::evaluate(refinement, omega, hi);
                evaluations += 2;
                const double c = md::refine_root(refinement, omega, lo, hi, lower, upper, full_tolerance, evaluations);
                if (c <= maximum) roots[row] = c;
            }
            break;
        }
        if (scanned < 32) break;
        fa = __shfl_sync(mask, fb, 31);
    }
    if (!lane) work[row] = evaluations;
}

__device__ double group_sample(const md::CompensatedProfile &profile, double omega, double c,
                               int probe, double hc, double hw) {
    const double sign = probe % 2 == 0 ? 1. : -1.;
    if (probe < 2) c *= exp(sign * hc);
    else omega *= exp(sign * hw);
    return evaluate_joint<true>(profile, omega, c);
}

// The ordered CPU solver still chooses the branch, using the preceding
// *physical* root and the guide's predicted increment. A speculative secant
// that cannot produce a tight signed interval in eight probes is discarded.
__global__ void preview_joint_periods(const double *models, const double *aux, const md::DoubleSingle *prepared,
                                      const double *periods, const double *center, DisbaCell *out,
                                      int batch, int count) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= batch * count) return;
    const int j = thread / batch, row = thread % batch, slot = row*count + j;
    auto &cell = out[slot];
    cell = DisbaCell{};
    if (!j || periods[j] > 1.35*periods[j-1] || !(periods[j] >= 6. && periods[j] <= 1000.)) return;
    const double hint = center[slot];
    const double cutoff = .99*models[(2*md::WindowProfile::L-1)*batch + row];
    if (!(hint > 1. && hint < cutoff && fabs(hint - center[slot-1]) <= .16)) return;
    const double omega = md::two_pi<double>() / periods[j];
    const md::CompensatedProfile profile{local_profile(models, aux, batch, row), prepared, row, batch};
    double a = hint, fa = evaluate_joint<false>(profile, omega, a);
    ++cell.refine_calls;
    const double target = .125 * full_tolerance * hint;
    double b = a - .002;
    for (int k = 0; k < 7 && isfinite(fa); ++k) {
        if (fa == 0.) {
            cell.root = a;
            return;
        }
        if (!(b > 1. && b < cutoff && fabs(b-hint) <= .12)) return;
        const double fb = evaluate_joint<false>(profile, omega, b);
        ++cell.refine_calls;
        if (!isfinite(fb)) return;
        if (fb == 0. || ((fa < 0.) != (fb < 0.) && fabs(b-a) <= target + 4.*DBL_EPSILON*hint)) {
            cell.root = fb == 0. ? b : .5*(a+b);
            return;
        }
        const double delta = fb*(a-b)/(fb-fa);
        if (!isfinite(delta)) return;
        a = b;
        fa = fb;
        b += copysign(fmax(target, fabs(delta)), delta);
    }
}

__device__ packed_group::Stencil group_stencil(unsigned mask, double v, int start) {
    return {__shfl_sync(mask, v, start, group_lanes), __shfl_sync(mask, v, start + 1, group_lanes),
            __shfl_sync(mask, v, start + 2, group_lanes), __shfl_sync(mask, v, start + 3, group_lanes)};
}

__global__ void solve_group_derivatives(const double *models, const double *aux, const double *periods,
                                        const double *phase, double *group, int *evaluations, int batch, int count) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= batch * count) return;
    const int row = item % batch, col = item / batch, slot = row*count + col;
    const int field = md::WindowProfile::L * batch;
    const double c = phase[slot], cutoff = models[2*field - batch + row];
    const bool supported = c > 0. && c < .98*cutoff && periods[col] >= 6. && periods[col] <= 1000.;
    group[slot] = supported ? md::analytic_group(local_profile(models, aux, batch, row),
                                               md::two_pi<double>()/periods[col], c) : NAN;
    evaluations[slot] = supported;
}

template<bool analytic>
__global__ void solve_group_periods(const double *models, const double *aux, const double *periods,
                                    const md::DoubleSingle *prepared, const double *phase,
                                    double *group, int *evaluations,
                                    int batch, int count) {
    const int lane = threadIdx.x % group_lanes;
    const int item = (blockIdx.x * blockDim.x + threadIdx.x) / group_lanes;
    if (item >= batch * count) return;
    const int col = item / batch, row = item % batch, slot = row * count + col;
    if constexpr (analytic) {
        if (isfinite(group[slot])) return;
    }
    const int field = md::WindowProfile::L * batch;
    const double cutoff = models[2 * field - batch + row];
    const double c = phase[slot];
    if (!(c > 0. && c < cutoff)) {
        if (!lane) {
            group[slot] = NAN;
            evaluations[slot] = 0;
        }
        return;
    }
    double hc = fmin(1e-3, .2 * log1p((cutoff-c)/c)), hw = 1e-3;
    double u = NAN;
    int work = 0;
    if (hc > 64.*DBL_EPSILON) {
        const unsigned mask = 0xffu << ((threadIdx.x % 32) / group_lanes * group_lanes);
        const md::CompensatedProfile profile{local_profile(models, aux, batch, row), prepared, row, batch};
        const double omega = md::two_pi<double>() / periods[col];
        const double fraction = lane < 4 ? 1. : .5;
        const double v = group_sample(profile, omega, c, lane % 4, fraction * hc, fraction * hw);
        auto coarse = group_stencil(mask, v, 0);
        auto fine = group_stencil(mask, v, 4);
        work = 8;
        u = packed_group::velocity_from_stencils(coarse, fine, c, hc, hw);
        for (int retry = 0; retry < 4 && !isfinite(u); ++retry) {
            hc *= .5;
            hw *= .5;
            if (!(hc > 64.*DBL_EPSILON)) break;
            coarse = fine;
            const double next = lane < 4 ? group_sample(profile, omega, c, lane, .5 * hc, .5 * hw) : NAN;
            fine = group_stencil(mask, next, 0);
            work += 4;
            u = packed_group::velocity_from_stencils(coarse, fine, c, hc, hw);
        }
    }
    if (!lane) {
        group[slot] = u;
        evaluations[slot] = analytic ? evaluations[slot] + work : work;
    }
}

}  // namespace

extern "C" int guided_joint_uses_fp64() {
#ifdef RAYLEIGH_JOINT_FP64
    return 1;
#else
    return 0;
#endif
}

extern "C" int prepare_guided_joint(const double *models, double *aux, void *prepared,
                                    int batch, cudaStream_t stream) {
    if (batch < 1) return cudaErrorInvalidValue;
    const int cells = md::WindowProfile::L * batch;
    prepare_joint_layers<<<(cells + 127) / 128, 128, 0, stream>>>(
        models, aux, static_cast<md::DoubleSingle *>(prepared), cells);
    return cudaGetLastError();
}

#ifdef RAYLEIGH_JOINT_FP64
extern "C" int pack_guided_joint_shen(const double *theta, const double *bounds, const double *coefficients,
                                     double *models, double *aux, int batch, cudaStream_t stream) {
    if (batch < 1) return cudaErrorInvalidValue;
    const dim3 threads(layer_tile_models, layer_threads);
    const dim3 blocks((batch + layer_tile_models - 1) / layer_tile_models,
                      (shen_profiles::layers + layer_tile_layers - 1) / layer_tile_layers);
    pack_joint_shen_layers<<<blocks, threads, 0, stream>>>(theta, bounds, coefficients, models, aux, batch);
    return cudaGetLastError();
}
#endif

extern "C" int seed_guided_joint(const double *models, const double *aux, const void *prepared,
                                 const double *periods, double *roots, int *work, int batch, cudaStream_t stream) {
    if (batch < 1) return cudaErrorInvalidValue;
    seed_joint_period<<<(batch + 3) / 4, 128, 0, stream>>>(
        models, aux, static_cast<const md::DoubleSingle *>(prepared), periods, roots, work, batch);
    return cudaGetLastError();
}

extern "C" int seed_guided_joint_hinted(const double *models, const double *aux, const void *prepared,
                                        const double *periods, double *roots, int *work,
                                        const double *centers, const double *widths, int batch, cudaStream_t stream) {
    if (batch < 1) return cudaErrorInvalidValue;
    seed_joint_period<<<(batch + 3) / 4, 128, 0, stream>>>(
        models, aux, static_cast<const md::DoubleSingle *>(prepared), periods, roots, work, batch, centers, widths);
    return cudaGetLastError();
}

extern "C" int run_guided_joint_windows(const double *models, const double *aux, const void *prepared,
                                        const double *periods, const double *center, const double *radii,
                                        const double *spacing, const double *tangent, void *output,
                                        double *next_tangent, int batch, int count, int threads, cudaStream_t stream) {
    if (batch < 1 || count < 1 || (threads != 32 && threads != 64)) return cudaErrorInvalidValue;
    const int slots = batch * count;
#ifdef RAYLEIGH_JOINT_FP64
    constexpr bool compensated = false;
#else
    constexpr bool compensated = true;
#endif
    solve_local_periods<true, compensated><<<(slots + threads - 1) / threads, threads, 0, stream>>>(
        models, aux, periods, center, radii, static_cast<DisbaCell *>(output), batch, count,
        spacing, tangent, next_tangent, static_cast<const md::DoubleSingle *>(prepared));
    return cudaGetLastError();
}

extern "C" int preview_guided_joint(const double *models, const double *aux, const void *prepared,
                                    const double *periods, const double *center, void *output,
                                    int batch, int count, cudaStream_t stream) {
    if (batch < 1 || count < 1) return cudaErrorInvalidValue;
    preview_joint_periods<<<(batch*count + 31)/32, 32, 0, stream>>>(
        models, aux, static_cast<const md::DoubleSingle *>(prepared), periods, center,
        static_cast<DisbaCell *>(output), batch, count);
    return cudaGetLastError();
}

extern "C" int run_guided_group(const double *models, const double *aux, const void *prepared, const double *periods,
                                 const double *phase, double *group, int *evaluations,
                                 int batch, int count, int analytic, cudaStream_t stream) {
    if (batch < 1 || count < 1) return cudaErrorInvalidValue;
    constexpr int threads = 128, slots_per_block = threads / group_lanes;
    const int blocks = (batch * count + slots_per_block - 1) / slots_per_block;
    const auto *layers = static_cast<const md::DoubleSingle *>(prepared);
    if (analytic) {
        solve_group_derivatives<<<(batch * count + threads - 1) / threads, threads, 0, stream>>>(
            models, aux, periods, phase, group, evaluations, batch, count);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        solve_group_periods<true><<<blocks, threads, 0, stream>>>(
            models, aux, periods, layers, phase, group, evaluations, batch, count);
    } else {
        solve_group_periods<false><<<blocks, threads, 0, stream>>>(
            models, aux, periods, layers, phase, group, evaluations, batch, count);
    }
    return cudaGetLastError();
}
