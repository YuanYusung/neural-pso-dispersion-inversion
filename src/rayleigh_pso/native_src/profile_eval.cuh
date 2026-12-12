#pragma once

#include <cuda_runtime.h>
#include <cfloat>

namespace md {
struct PackedProfile;
__host__ __device__ __forceinline__ double evaluate(const PackedProfile &, double, double);
__host__ __device__ __forceinline__ double coordinate_floor(const PackedProfile &) {
    return 16. * DBL_EPSILON;
}
#ifdef __CUDACC__
struct WindowProfile;
struct OrderedProfile;
struct CompensatedProfile;
__host__ __device__ __forceinline__ double evaluate(const WindowProfile &, double, double);
__host__ __device__ __forceinline__ double evaluate(const OrderedProfile &, double, double);
__host__ __device__ __forceinline__ double evaluate(const CompensatedProfile &, double, double);
__host__ __device__ __forceinline__ double coordinate_floor(const WindowProfile &) {
    return 16. * DBL_EPSILON;
}
__host__ __device__ __forceinline__ double coordinate_floor(const OrderedProfile &) {
    return 16. * DBL_EPSILON;
}
__host__ __device__ __forceinline__ double coordinate_floor(const CompensatedProfile &) {
    return 16. * DBL_EPSILON;
}
#endif
}  // namespace md

#include "common/physics.hpp"

#ifndef RAYLEIGH_SMALL_LAYER
#define RAYLEIGH_SMALL_LAYER 0
#endif
#ifndef RAYLEIGH_NORM_STRIDE
#define RAYLEIGH_NORM_STRIDE 1
#endif

namespace md {

struct ProfileColumn {
    const double *data;
    int stride;

    MD_HD double operator[](int layer) const { return data[layer * stride]; }
};

struct PackedProfile {
#ifdef RAYLEIGH_SHEN_2016
    static constexpr int L = 401;
#else
    static constexpr int L = 301;
#endif
    static constexpr int refinement = 1;
    ProfileColumn vp, vs, rho;
    const double *ka, *kb, *gammk, *irho, *irho2;
#ifdef RAYLEIGH_SHEN_2016
    ProfileColumn h;
#endif
};

MD_HD double even_series(double z, double c1, double c2, double c3, double c4,
                         double c5, double c6, double c7, double c8) {
    const double z2 = z*z, z4 = z2*z2;
    const double low = MD_FMA(z2, MD_FMA(z, c3, c2), MD_FMA(z, c1, 1.));
    const double high = MD_FMA(z2, MD_FMA(z, c7, c6), MD_FMA(z, c5, c4));
    return MD_FMA(z4, MD_FMA(z4, c8, high), low);
}

MD_HD double layer_cosine(double z) {
    return even_series(z, 1./2., 1./24., 1./720., 1./40320.,
                       1./3628800., 1./479001600., 1./87178291200., 1./20922789888000.);
}

MD_HD double layer_sinc(double z) {
    return even_series(z, 1./6., 1./120., 1./5040., 1./362880.,
                       1./39916800., 1./6227020800., 1./1307674368000., 1./355687428096000.);
}

MD_HD VarOut<double> layer_products(double wavenumber, double ka, double kb, double thickness = .5) {
    const double p2 = (wavenumber+ka)*(wavenumber-ka);
    const double q2 = (wavenumber+kb)*(wavenumber-kb);
    if constexpr (RAYLEIGH_SMALL_LAYER) {
        const double h2 = thickness*thickness;
        const double p_arg = h2 * p2, q_arg = h2 * q2;
        if (MD_FABS(p_arg) <= .5625 && MD_FABS(q_arg) <= .5625) {
            // Signed squared arguments cover cosine and cosh with one series.
            // The exponential attenuation is a common positive multiplier of
            // the whole compound matrix, so normalization cancels it exactly
            // in real arithmetic. At |p|,|q| <= .75 the first neglected cosine
            // term is .75^18 / 18!, below 9e-19.
            const double cp = layer_cosine(p_arg), cq = layer_cosine(q_arg);
            const double w = thickness*layer_sinc(p_arg), y = thickness*layer_sinc(q_arg);
            const double x = p2*w, z = q2*y;
            return {w, cp, 1., cp*cq, cp*y, cp*z, cq*w, cq*x, x*y, x*z, w*y, w*z};
        }
    }
    const double ra = MD_SQRT(MD_FABS(p2)), rb = MD_SQRT(MD_FABS(q2));
    return dunkin_var<double, true>(ra*thickness, rb*thickness, ra, rb,
                                    wavenumber, ka, kb, thickness);
}

template<bool shape = false>
MD_HD double evaluate_packed(const PackedProfile &m, double omega, double c) {
    const double wvno = omega/c, wvno2 = wvno*wvno;
    constexpr int last = PackedProfile::L-1;
    const double ka0 = m.ka[last], kb0 = m.kb[last], g0 = m.gammk[last];
    const double ra = MD_SQRT((wvno+ka0)*MD_FABS(wvno-ka0));
    const double rb = MD_SQRT((wvno+kb0)*MD_FABS(wvno-kb0));
    const double gm = g0*wvno2, gm1 = gm-1.;
    const double rho = m.rho[last];
    double e[5] = {
        rho*rho*(gm1*gm1-gm*g0*ra*rb), -rho*ra, rho*(gm1-g0*ra*rb),
        rho*rb, wvno2-ra*rb,
    };
    for (int layer=last-1; layer>=0; --layer) {
        const double g = m.gammk[layer], material_rho = m.rho[layer];
#ifdef RAYLEIGH_SHEN_2016
        const auto products = layer_products(wvno, m.ka[layer], m.kb[layer], m.h[layer]);
#else
        const auto products = layer_products(wvno, m.ka[layer], m.kb[layer]);
#endif
        double out[5];
        dunkin_apply_fast(wvno2, g*wvno2, g, material_rho, products,
                          m.irho[layer], m.irho2[layer], e, out);
        if (layer % RAYLEIGH_NORM_STRIDE == 0) {
            double maximum = dunkin_max_amplitude(out);
            if (maximum < 1e-40) maximum = 1.;
            const double inverse = 1./maximum;
            #pragma unroll
            for (int i=0; i<5; ++i) out[i] *= inverse;
        }
        #pragma unroll
        for (int i=0; i<5; ++i) e[i] = out[i];
    }
    if constexpr (shape) {
        double norm2 = shape_small<double>();
        for (double x : e) norm2 += x*x;
        return e[0]/MD_SQRT(norm2);
    }
    return e[0];
}

MD_HD double evaluate(const PackedProfile &m, double omega, double c) {
    return evaluate_packed(m, omega, c);
}

}  // namespace md
