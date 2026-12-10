#pragma once

#if defined(__AVX__) && defined(__FMA__)
#include <immintrin.h>

namespace rayleigh_cpu {

inline md::VarOut<double> small_layer_products(double p2, double q2, double p_arg, double q_arg, double h) {
    // Evaluate the two cosine and two sinc series together, preserving the
    // coefficients and the multiply/FMA order of the scalar packed evaluator.
    const auto pair = [](double cosine, double sinc) {
        return _mm256_setr_pd(cosine, cosine, sinc, sinc);
    };
    const auto z = _mm256_setr_pd(p_arg, q_arg, p_arg, q_arg);
    const auto z2 = _mm256_mul_pd(z, z);
    const auto z4 = _mm256_mul_pd(z2, z2);
    const auto low = _mm256_fmadd_pd(z2,
        _mm256_fmadd_pd(z, pair(1./720., 1./5040.), pair(1./24., 1./120.)),
        _mm256_fmadd_pd(z, pair(1./2., 1./6.), _mm256_set1_pd(1.)));
    const auto high = _mm256_fmadd_pd(z2,
        _mm256_fmadd_pd(z, pair(1./87178291200., 1./1307674368000.),
                          pair(1./479001600., 1./6227020800.)),
        _mm256_fmadd_pd(z, pair(1./3628800., 1./39916800.), pair(1./40320., 1./362880.)));
    const auto packed = _mm256_fmadd_pd(z4,
        _mm256_fmadd_pd(z4, pair(1./20922789888000., 1./355687428096000.), high), low);
    alignas(32) double values[4];
    _mm256_store_pd(values, packed);
    const double cp = values[0], cq = values[1];
    const double w = h*values[2], y = h*values[3];
    const double x = p2*w, z_value = q2*y;
    return {w, cp, 1., cp*cq, cp*y, cp*z_value, cq*w, cq*x, x*y, x*z_value, w*y, w*z_value};
}

}  // namespace rayleigh_cpu
#endif
