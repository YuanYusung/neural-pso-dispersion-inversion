#pragma once

namespace md {

// One lane evaluates a physical bracket for one period. Layer coefficients
// are shared across periods, with neighboring lanes reading neighboring models.
struct WindowProfile {
    static constexpr int L = PackedProfile::L;
    static constexpr int refinement = 1;
    ProfileColumn rho, ivp, ivs, twice_vs2, irho;
#ifdef RAYLEIGH_SHEN_2016
    ProfileColumn thickness;
#endif
};

struct OrderedProfile {
    static constexpr int L = WindowProfile::L;
    static constexpr int refinement = 1;
    ProfileColumn vp, vs;
    WindowProfile window;
};

template<class T, bool extended = false, bool wide_args = extended, bool shape = false>
MD_HD double evaluate_window(const WindowProfile &m, T omega, T speed) {
    // Scale the compound vector by powers of horizontal wavenumber. Setting
    // k = 1 in the contraction preserves the dimensional secular zero.
    const T inverse_speed = T(1) / speed;
    const T scaled = extended && omega < T(1e-4) ? speed * T(1e-4) / omega : speed;
    const T inverse_scaled = extended ? T(1) / scaled : inverse_speed;
    const T inverse_speed2 = inverse_scaled * inverse_scaled;
    const T k = omega * inverse_speed;
#ifndef RAYLEIGH_SHEN_2016
    const T kh = T(.5) * omega * inverse_speed, kh2 = kh * kh;
#endif
    constexpr int last = WindowProfile::L - 1;
    const T cp = scaled * T(m.ivp[last]), cs = scaled * T(m.ivs[last]);
    const T pp0 = fma(-cp, cp, T(1)), qq0 = fma(-cs, cs, T(1));
    const T p = sqrt(extended ? fabs(pp0) : fmax(T(0), pp0));
    const T q = sqrt(extended ? fabs(qq0) : fmax(T(0), qq0));
    const T gamma = T(m.twice_vs2[last]) * inverse_speed2, gm1 = gamma - T(1);
    const T density = T(m.rho[last]), pq = p * q;
    T e[5] = {
        density * density * (gm1 * gm1 - gamma * gamma * pq),
        -density * p, density * (gm1 - gamma * pq), density * q, T(1) - pq,
    };
    int exponent = 0;
    for (int layer = last - 1; layer >= 0; --layer) {
#ifdef RAYLEIGH_SHEN_2016
        const T kh = T(m.thickness[layer]) * k, kh2 = kh * kh;
#endif
        const T up = scaled * T(m.ivp[layer]), us = scaled * T(m.ivs[layer]);
        const T pp = fma(-up, up, T(1)), qq = fma(-us, us, T(1));
        const T a = kh2 * pp, b = kh2 * qq;
        T cosp, cosq, w, y;
        if constexpr (sizeof(T) == sizeof(float)) {
            cosp = fma(a, fma(a, fma(a, T(1. / 720.), T(1. / 24.)), T(.5)), T(1));
            cosq = fma(b, fma(b, fma(b, T(1. / 720.), T(1. / 24.)), T(.5)), T(1));
            w = kh * fma(a, fma(a, fma(a, T(1. / 5040.), T(1. / 120.)), T(1. / 6.)), T(1));
            y = kh * fma(b, fma(b, fma(b, T(1. / 5040.), T(1. / 120.)), T(1. / 6.)), T(1));
        } else {
            cosp = layer_cosine(a);
            cosq = layer_cosine(b);
            w = kh * layer_sinc(a);
            y = kh * layer_sinc(b);
        }
        const T x = pp * w, z = qq * y;
        VarOut<T> product = {w, cosp, T(1), cosp * cosq, cosp * y, cosp * z,
                             cosq * w, cosq * x, x * y, x * z, w * y, w * z};
        if constexpr (wide_args) {
            if (fabs(a) > T(.5625) || fabs(b) > T(.5625)) {
                const T ra = sqrt(fabs(pp)), rb = sqrt(fabs(qq));
                product = dunkin_var<T, true>(kh * ra, kh * rb, ra, rb, T(1), up, us, kh);
            }
        }
        const T g = T(m.twice_vs2[layer]) * inverse_speed2, ir = T(m.irho[layer]);
        T next[5];
        dunkin_apply_fast(T(1), g, g, T(m.rho[layer]), product, ir, ir * ir, e, next);
        if (layer % 8 == 0) {
            const T amplitude = dunkin_max_amplitude(next);
            const int shift = amplitude > T(0x1p32) ? 32 : amplitude < T(0x1p-32) ? -32 : 0;
            const T scale = shift > 0 ? T(0x1p-32) : shift < 0 ? T(0x1p32) : T(1);
            if constexpr (!shape) exponent += shift;
            #pragma unroll
            for (int i = 0; i < 5; ++i) next[i] *= scale;
        }
        #pragma unroll
        for (int i = 0; i < 5; ++i) e[i] = next[i];
    }
    if constexpr (shape) {
        // Undo the component scaling before normalizing the signed equation.
        const T e1 = e[1] * k, e3 = e[3] * k, e4 = e[4] * (k*k);
        return e[0] / sqrt(e[0]*e[0] + e1*e1 + e[2]*e[2] + e3*e3 + e4*e4 + shape_small<T>());
    }
    return ldexp(static_cast<double>(e[0]), exponent);
}

MD_HD double evaluate(const WindowProfile &m, double omega, double speed) {
#ifdef RAYLEIGH_SHEN_2016
    return evaluate_window<double, false, true>(m, omega, speed);
#else
    return evaluate_window(m, omega, speed);
#endif
}

__device__ __noinline__ double ordered_small_layers(const WindowProfile &m, double omega, double speed) {
    return evaluate_window<double, true, false>(m, omega, speed);
}

__device__ __noinline__ double ordered_wide_layers(const WindowProfile &m, double omega, double speed) {
    return evaluate_window<double, true, true>(m, omega, speed);
}

MD_HD double evaluate(const OrderedProfile &m, double omega, double speed) {
#ifdef __CUDA_ARCH__
    // The prior bounds Vs below by .8 km/s. These two checks bound both
    // signed squared eigenfunction arguments by .5625 for all 301 layers.
    if (omega >= 1e-4 && omega <= 1.2 && omega <= 1.5 * speed) {
        return ordered_small_layers(m.window, omega, speed);
    }
    return ordered_wide_layers(m.window, omega, speed);
#else
    return evaluate_window<double, true>(m.window, omega, speed);
#endif
}

}  // namespace md

#include "compensated_eval.cuh"

namespace {

__device__ md::WindowProfile local_profile(const double *models, const double *aux, int batch, int row) {
    const int field = batch * md::WindowProfile::L;
    return {{models + 2 * field + row, batch}, {aux + row, batch}, {aux + field + row, batch},
            {aux + 2 * field + row, batch}, {aux + 3 * field + row, batch},
#ifdef RAYLEIGH_SHEN_2016
            {models + 3 * field + row, batch},
#endif
    };
}

__global__ void prepare_local_layers(const double *models, double *aux, int cells) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cells; i += blockDim.x * gridDim.x) {
        const double vs = models[cells + i];
        aux[i] = 1. / models[i];
        aux[cells + i] = 1. / vs;
        aux[2 * cells + i] = 2. * vs * vs;
        aux[3 * cells + i] = 1. / models[2 * cells + i];
    }
}

template<class Profile>
__device__ void solve_neural_window(const Profile &profile, double omega, double center,
                                    double limit, double spacing, double prior_slope, double cutoff,
                                    double &slope_out, DisbaCell &cell) {
    const double target = .125 * full_tolerance * center;
    const double left = fmax(1., center - limit), right = fmin(.99 * cutoff, center + limit);
    const auto probe = [&](double c) {
        ++cell.refine_calls;
        return md::evaluate(profile, omega, c);
    };
    if (limit <= target) {
        const double a = center - .5 * target, b = center + .5 * target;
        const double fa = probe(a), fb = probe(b);
        if (std::isfinite(fa) && std::isfinite(fb) && (fa == 0. || fb == 0. || (fa < 0.) != (fb < 0.))) {
            cell.root = center;
            slope_out = (fb - fa) / (b - a);
        }
        return;
    }
    double a = center, fa = probe(a);
    if (!std::isfinite(fa)) return;
    if (fa == 0.) {
        cell.root = a;
        slope_out = prior_slope;
        return;
    }
    double delta = -fa / prior_slope;
    if (!(std::abs(delta) < fmin(limit, 4. * spacing))) delta = spacing;
    if (std::abs(delta) < target) delta = copysign(target, delta);
    double b = a + delta;
    double lo = NAN, hi = NAN, flo = NAN, fhi = NAN;
    for (int i = 0; i < 6 && b > left && b < right && b != a; ++i) {
        const double fb = probe(b);
        if (!std::isfinite(fb)) break;
        const double slope = (fb - fa) / (b - a);
        if (fb == 0.) {
            cell.root = b;
            slope_out = slope;
            return;
        }
        if (b > lo && b < hi) {
            // Keep tightening the existing bracket even when the last two
            // secant iterates approach the zero from the same side.
            if ((fb < 0.) == (flo < 0.)) {
                lo = b;
                flo = fb;
            } else {
                hi = b;
                fhi = fb;
            }
        } else if ((fa < 0.) != (fb < 0.) && (!std::isfinite(lo) || std::abs(b - a) < hi - lo)) {
            lo = fmin(a, b);
            hi = fmax(a, b);
            flo = a < b ? fa : fb;
            fhi = a < b ? fb : fa;
        }
        if (hi - lo <= target + 4. * DBL_EPSILON * center) {
            cell.root = .5 * (lo + hi);
            slope_out = (fhi - flo) / (hi - lo);
            return;
        }
        const double correction = -fb / slope;
        if (!std::isfinite(correction)) break;
        // Verify the proposed zero with a signed interval, even with a cached tangent.
        const double next = b + copysign(fmax(std::abs(correction), target), correction);
        a = b;
        fa = fb;
        b = next;
    }
    if (!std::isfinite(lo) && left > 1. && right < .99 * cutoff) {
        lo = left;
        hi = right;
        flo = probe(lo);
        fhi = probe(hi);
    }
    if (std::isfinite(flo) && std::isfinite(fhi) && (flo == 0. || fhi == 0. || (flo < 0.) != (fhi < 0.))) {
        cell.root = md::refine_root(profile, omega, lo, hi, flo, fhi, full_tolerance, cell.refine_calls);
        slope_out = (fhi - flo) / (hi - lo);
    }
}

template<bool neural, bool compensated = false>
__global__ void solve_local_periods(const double *models, const double *aux, const double *periods,
                                    const double *guess, const double *radius, DisbaCell *out, int batch, int count,
                                    const double *spacing, const double *tangent, double *next_tangent,
                                    const md::DoubleSingle *prepared = nullptr) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= batch * count) return;
    const int j = thread / batch, row = thread % batch, slot = row * count + j;
    auto &cell = out[slot];
    cell = DisbaCell{};
    if constexpr (neural) next_tangent[slot] = NAN;
    const double center = guess[slot], width = radius[slot];
    constexpr int layers = md::WindowProfile::L;
    const int field = batch * layers;
    const double cutoff = models[field + (layers - 1) * batch + row];
    if (!(center > 1. && center < .99 * cutoff && width > 0. && periods[j] >= 6. && periods[j] <= 1000.)) return;
    const double omega = md::two_pi<double>() / periods[j];
    const auto profile = local_profile(models, aux, batch, row);
    const double bound = fmin(.012, width);
    if constexpr (neural) {
        if constexpr (compensated) {
            const md::CompensatedProfile fast{profile, prepared, row, batch};
            solve_neural_window(fast, omega, center, bound, spacing[slot], tangent[slot], cutoff,
                                next_tangent[slot], cell);
        } else {
            solve_neural_window(profile, omega, center, bound, spacing[slot], tangent[slot], cutoff,
                                next_tangent[slot], cell);
        }
        return;
    }
    const double target = .125 * full_tolerance * center;
    if (bound <= target) {
        const double a = center - .5 * target, b = center + .5 * target;
        const double fa = md::evaluate(profile, omega, a), fb = md::evaluate(profile, omega, b);
        cell.refine_calls = 2;
        if (std::isfinite(fa) && std::isfinite(fb) && (fa == 0. || fb == 0. || (fa < 0.) != (fb < 0.))) {
            cell.root = center;
        }
        return;
    }
    constexpr float derivative_offset = .002f;
    const float trial = static_cast<float>(center), frequency = static_cast<float>(omega);
    const double below = md::evaluate_window(profile, frequency, trial - derivative_offset);
    const double above = md::evaluate_window(profile, frequency, trial + derivative_offset);
    const double coarse = md::evaluate_window(profile, frequency, trial);
    cell.scan_calls = 3;
    double slope = (above - below) / (2. * derivative_offset);
    double x = center - coarse / slope;
    if (!(std::abs(x - center) <= bound && x > 1. && x < .99 * cutoff)) return;
    double previous = NAN, residual = NAN;
    for (int i = 0; i < 4; ++i) {
        const double f = md::evaluate(profile, omega, x);
        ++cell.refine_calls;
        if (f == 0.) {
            cell.root = x;
            return;
        }
        if (i && x != previous && f != residual) slope = (f - residual) / (x - previous);
        const double error = f / slope;
        if (!(std::isfinite(error) && slope != 0.)) return;
        if (std::abs(error) < .9 * target) {
            const double y = x - copysign(target, error);
            const double other = md::evaluate(profile, omega, y);
            ++cell.refine_calls;
            if (std::isfinite(other) && (other == 0. || (other < 0.) != (f < 0.))) {
                cell.root = .5 * (x + y);
                return;
            }
        }
        previous = x;
        residual = f;
        x -= error;
        if (!(x != previous && std::abs(x - center) <= bound && x > 1. && x < .99 * cutoff)) break;
    }
    const double a = center - bound, b = center + bound;
    if (a > 1. && b < .99 * cutoff) {
        const double fa = md::evaluate(profile, omega, a), fb = md::evaluate(profile, omega, b);
        cell.refine_calls += 2;
        if (std::isfinite(fa) && std::isfinite(fb) && (fa == 0. || fb == 0. || (fa < 0.) != (fb < 0.))) {
            cell.root = md::refine_root(profile, omega, a, b, fa, fb, full_tolerance, cell.refine_calls);
        }
    }
}

}  // namespace

extern "C" int run_guided_local_packed(const double *models, const double *periods, const double *center,
                                       const double *radii, void *output, double *workspace,
                                       int batch, int count, int threads, cudaStream_t stream) {
    if (batch < 1 || count < 1 || (threads != 32 && threads != 64 && threads != 128)) return cudaErrorInvalidValue;
    const int layers = md::WindowProfile::L * batch;
    prepare_local_layers<<<(layers + 127) / 128, 128, 0, stream>>>(models, workspace, layers);
    const int slots = batch * count;
    auto *out = static_cast<DisbaCell *>(output);
    solve_local_periods<false><<<(slots + threads - 1) / threads, threads, 0, stream>>>(
        models, workspace, periods, center, radii, out, batch, count, nullptr, nullptr, nullptr);
    return cudaGetLastError();
}

extern "C" int run_guided_neural_packed(const double *models, const double *periods, const double *center,
                                        const double *radii, const double *spacing, const double *tangent,
                                        void *output, double *next_tangent, double *workspace,
                                        int batch, int count, int threads, cudaStream_t stream) {
    if (batch < 1 || count < 1 || (threads != 32 && threads != 64 && threads != 128)) return cudaErrorInvalidValue;
    const int layers = md::WindowProfile::L * batch, slots = batch * count;
    prepare_local_layers<<<(layers + 127) / 128, 128, 0, stream>>>(models, workspace, layers);
    solve_local_periods<true><<<(slots + threads - 1) / threads, threads, 0, stream>>>(
        models, workspace, periods, center, radii, static_cast<DisbaCell *>(output),
        batch, count, spacing, tangent, next_tangent);
    return cudaGetLastError();
}
