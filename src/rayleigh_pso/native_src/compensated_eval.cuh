#pragma once

namespace md {

// A float pair retains the rounded result and its residual. The layer
// recurrence stays on the GPU's FP32 units, including the cancellation
// in the compound determinant. Root brackets and stencil reductions use FP64.
struct DoubleSingle {
    float hi, lo;

    MD_HD explicit DoubleSingle(double value) : hi(static_cast<float>(value)), lo(float(value - double(hi))) {}
    MD_HD DoubleSingle(float high, float low) : hi(high), lo(low) {}
    MD_HD double value() const { return double(hi) + double(lo); }
};

MD_HD DoubleSingle renormalize(float high, float low) {
    const float sum = high + low;
    return {sum, low - (sum - high)};
}

MD_HD DoubleSingle operator+(DoubleSingle a, DoubleSingle b) {
    const float sum = a.hi + b.hi, part = sum - a.hi;
    const float error = (a.hi - (sum - part)) + (b.hi - part);
    return renormalize(sum, error + (a.lo + b.lo));
}

MD_HD DoubleSingle operator-(DoubleSingle a) { return {-a.hi, -a.lo}; }

MD_HD DoubleSingle operator-(DoubleSingle a, DoubleSingle b) { return a + (-b); }

MD_HD DoubleSingle operator*(DoubleSingle a, DoubleSingle b) {
    const float product = a.hi * b.hi;
    const float remainder = fmaf(a.hi, b.hi, -product);
    return renormalize(product, fmaf(a.lo, b.hi, fmaf(a.hi, b.lo, remainder)));
}

MD_HD DoubleSingle fma(DoubleSingle a, DoubleSingle b, DoubleSingle c) {
    const float product = a.hi * b.hi;
    const float remainder = fmaf(a.hi, b.hi, -product);
    const float error = fmaf(a.lo, b.hi, fmaf(a.hi, b.lo, remainder));
    const float sum = product + c.hi, part = sum - product;
    const float add_error = (product - (sum - part)) + (c.hi - part);
    return renormalize(sum, add_error + (error + c.lo));
}

struct CompensatedProfile {
    static constexpr int refinement = 1;
    WindowProfile exact;
    const DoubleSingle *layers;
    int row, batch;

    MD_HD DoubleSingle at(int field, int layer) const {
        return layers[(field * WindowProfile::L + layer) * batch + row];
    }
};

// Keep terms through degree four in compensated arithmetic. At the maximum
// small-layer argument, FP32 rounding in the remaining terms is below 1e-14.
template<bool cosine>
MD_HD DoubleSingle compensated_series(DoubleSingle z) {
    constexpr double c1 = cosine ? 1./2. : 1./6.;
    constexpr double c2 = cosine ? 1./24. : 1./120.;
    constexpr double c3 = cosine ? 1./720. : 1./5040.;
    constexpr double c4 = cosine ? 1./40320. : 1./362880.;
    constexpr float c5 = cosine ? 1.f/3628800.f : 1.f/39916800.f;
    constexpr float c6 = cosine ? 1.f/479001600.f : 1.f/6227020800.f;
    constexpr float c7 = cosine ? 1.f/87178291200.f : 1.f/1307674368000.f;
    const DoubleSingle tail(fmaf(z.hi, fmaf(z.hi, c7, c6), c5), 0.f);
    const auto top = fma(z, tail, DoubleSingle(c4));
    return fma(z, fma(z, fma(z, fma(z, top, DoubleSingle(c3)), DoubleSingle(c2)),
                      DoubleSingle(c1)), DoubleSingle(1.));
}

template<bool shape>
__device__ __noinline__ double compensated_secular(const CompensatedProfile &m, double omega, double c) {
    using T = DoubleSingle;
    constexpr int last = WindowProfile::L - 1;
    const double wavenumber = omega/c, speed2 = c*c;
    const T k(wavenumber), speed(c), inverse_speed2(1./speed2), one(1.);
    const auto &exact = m.exact;
    const double cp = c*exact.ivp[last], cs = c*exact.ivs[last];
    const double p = sqrt(fmax(0., ::fma(-cp, cp, 1.))), q = sqrt(fmax(0., ::fma(-cs, cs, 1.)));
    const double density = exact.rho[last], gamma = exact.twice_vs2[last]/speed2;
    const double gm = gamma - 1., pq = p*q;
    T e[5] = {T(density*density*(gm*gm - gamma*gamma*pq)), T(-density*p),
              T(density*(gm - gamma*pq)), T(density*q), T(1. - pq)};
    int exponent = 0;
    for (int layer = last - 1; layer >= 0; --layer) {
#ifdef RAYLEIGH_SHEN_2016
        const T kh = k*m.at(5, layer);
#else
        const T kh = k*T(.5);
#endif
        const T kh2 = kh*kh;
        const T up = speed*m.at(0, layer), us = speed*m.at(1, layer);
        const T pp = fma(-up, up, one), qq = fma(-us, us, one);
        const T a = kh2*pp, b = kh2*qq;
        if (fabsf(a.hi) >= .5625f || fabsf(b.hi) >= .5625f) return NAN;
        const T cp = compensated_series<true>(a), cq = compensated_series<true>(b);
        const T w = kh*compensated_series<false>(a), y = kh*compensated_series<false>(b);
        const T x = pp*w, z = qq*y;
        const VarOut<T> products = {w, cp, one, cp*cq, cp*y, cp*z, cq*w, cq*x, x*y, x*z, w*y, w*z};
        const T g = m.at(2, layer)*inverse_speed2, ir = m.at(3, layer);
        T next[5] = {T(0.), T(0.), T(0.), T(0.), T(0.)};
        dunkin_apply_fast(one, g, g, m.at(4, layer), products, ir, ir*ir, e, next);
        if (layer % 8 == 0) {
            float amplitude = 0.f;
            #pragma unroll
            for (int i = 0; i < 5; ++i) amplitude = fmaxf(amplitude, fabsf(next[i].hi));
            const int shift = amplitude > 0x1p32f ? 32 : amplitude < 0x1p-32f ? -32 : 0;
            const float scale = shift > 0 ? 0x1p-32f : shift < 0 ? 0x1p32f : 1.f;
            if constexpr (!shape) exponent += shift;
            #pragma unroll
            for (int i = 0; i < 5; ++i) next[i] = {next[i].hi*scale, next[i].lo*scale};
        }
        #pragma unroll
        for (int i = 0; i < 5; ++i) e[i] = next[i];
    }
    if constexpr (shape) {
        const double e0 = e[0].value(), e1 = e[1].value()*wavenumber, e2 = e[2].value();
        const double e3 = e[3].value()*wavenumber, e4 = e[4].value()*(wavenumber*wavenumber);
        return e0 / sqrt(e0*e0 + e1*e1 + e2*e2 + e3*e3 + e4*e4 + shape_small<double>());
    }
    return ldexp(e[0].value(), exponent);
}

template<bool shape>
MD_HD double evaluate_compensated(const CompensatedProfile &m, double omega, double c) {
#ifdef __CUDA_ARCH__
    const double value = compensated_secular<shape>(m, omega, c);
    if (isfinite(value)) return value;
#endif
    return evaluate_window<double, false, true, shape>(m.exact, omega, c);
}

MD_HD double evaluate(const CompensatedProfile &m, double omega, double c) {
    return evaluate_compensated<false>(m, omega, c);
}

}  // namespace md
