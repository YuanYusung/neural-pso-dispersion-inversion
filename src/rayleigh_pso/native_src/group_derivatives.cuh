#pragma once

namespace md {

// Forward derivatives with respect to log(c) and log(omega).
#ifdef __CUDACC__
using GroupScalar = float;
#else
using GroupScalar = double;
struct WindowProfile {
    static constexpr int L = PackedProfile::L;
    ProfileColumn rho, ivp, ivs, twice_vs2, irho;
#ifdef RAYLEIGH_SHEN_2016
    ProfileColumn thickness;
#endif
};
#endif

MD_HD GroupScalar group_fma(GroupScalar a, GroupScalar b, GroupScalar c) {
#ifdef __CUDACC__
    return fmaf(a, b, c);
#else
    return MD_FMA(a, b, c);
#endif
}

struct GroupJet {
    GroupScalar value, dc, dw;

    MD_HD explicit GroupJet(GroupScalar v = 0.f, GroupScalar c = 0.f, GroupScalar w = 0.f) : value(v), dc(c), dw(w) {}
};

MD_HD GroupJet operator+(GroupJet a, GroupJet b) {
    return GroupJet(a.value+b.value, a.dc+b.dc, a.dw+b.dw);
}
MD_HD GroupJet operator-(GroupJet a) { return GroupJet(-a.value, -a.dc, -a.dw); }
MD_HD GroupJet operator-(GroupJet a, GroupJet b) { return a + (-b); }

MD_HD GroupJet operator*(GroupJet a, GroupJet b) {
    return GroupJet(a.value*b.value, group_fma(a.dc, b.value, a.value*b.dc), group_fma(a.dw, b.value, a.value*b.dw));
}

MD_HD GroupJet fma(GroupJet a, GroupJet b, GroupJet c) {
    return GroupJet(group_fma(a.value, b.value, c.value),
                    group_fma(a.dc, b.value, group_fma(a.value, b.dc, c.dc)),
                    group_fma(a.dw, b.value, group_fma(a.value, b.dw, c.dw)));
}

#ifdef __CUDACC__
MD_HD GroupJet group_cosine_offset(GroupJet z, float sinc) {
    const float a = z.value;
    const float value = a*fmaf(a, fmaf(a, fmaf(a, fmaf(a, 1.f/3628800.f, 1.f/40320.f),
                               1.f/720.f), 1.f/24.f), .5f);
    return GroupJet(value, .5f*sinc*z.dc, .5f*sinc*z.dw);
}

MD_HD GroupJet group_sinc(GroupJet z) {
    const float a = z.value;
    const float value = fmaf(a, fmaf(a, fmaf(a, fmaf(a, fmaf(a, 1.f/39916800.f, 1.f/362880.f),
                           1.f/5040.f), 1.f/120.f), 1.f/6.f), 1.f);
    const float slope = fmaf(a, fmaf(a, fmaf(a, 1.f/90720.f, 1.f/1680.f), 1.f/60.f), 1.f/6.f);
    return GroupJet(value, slope*z.dc, slope*z.dw);
}

__device__ __noinline__
#else
// Differentiate the same degree-eight power series used by the FP64 phase
// solve. Keep the offset separate to avoid subtracting two nearly equal cosines.
MD_HD GroupJet group_cosine_offset(GroupJet z, double sinc) {
    const double a = z.value;
    const double high = MD_FMA(a, MD_FMA(a, MD_FMA(a, 1./20922789888000., 1./87178291200.),
                                         1./479001600.), 1./3628800.);
    const double low = MD_FMA(a, MD_FMA(a, MD_FMA(a, 1./40320., 1./720.), 1./24.), .5);
    const double a2 = a*a;
    return GroupJet(a*MD_FMA(a2*a2, high, low), .5*sinc*z.dc, .5*sinc*z.dw);
}

MD_HD GroupJet group_sinc(GroupJet z) {
    const double a = z.value, a2 = a*a;
    const double high = MD_FMA(a, MD_FMA(a, MD_FMA(a, 8./355687428096000., 7./1307674368000.),
                                         6./6227020800.), 5./39916800.);
    const double low = MD_FMA(a, MD_FMA(a, MD_FMA(a, 4./362880., 3./5040.), 2./120.), 1./6.);
    const double slope = MD_FMA(a2*a2, high, low);
    return GroupJet(layer_sinc(a), slope*z.dc, slope*z.dw);
}
inline
#endif
double analytic_group(const WindowProfile &m, double omega, double c) {
    using J = GroupJet;
    using T = GroupScalar;
    constexpr int last = WindowProfile::L - 1;
    const double cp = c*m.ivp[last], cs = c*m.ivs[last], inv_c2 = 1./(c*c);
    const double pp = sqrt(::fma(-cp, cp, 1.)), ss = sqrt(::fma(-cs, cs, 1.));
    const T g0 = T(m.twice_vs2[last]*inv_c2), rho = T(m.rho[last]);
    const J p{T(pp), T(-cp*cp/pp)}, q{T(ss), T(-cs*cs/ss)};
    const J one(1.f), g(g0, -2.f*g0), gm1 = g - one, pq = p*q;
    J e[5] = {J(rho*rho)*(gm1*gm1 - g*g*pq), J(-rho)*p, J(rho)*(gm1 - g*pq), J(rho)*q, one - pq};
    const T k = T(omega/c), speed2 = T(c*c), inverse_speed2 = T(inv_c2);
    for (int j = last - 1; j >= 0; --j) {
#ifdef RAYLEIGH_SHEN_2016
        const T kh = k*T(m.thickness[j]);
#else
        const T kh = .5f*k;
#endif
        const T kh2 = kh*kh, ivp = T(m.ivp[j]), ivs = T(m.ivs[j]);
        const T pg = speed2*(ivp*ivp), qg = speed2*(ivs*ivs);
        const J pp(1.f-pg, -2.f*pg), qq(1.f-qg, -2.f*qg);
        const T a = kh2*pp.value, b = kh2*qq.value;
        if (MD_FABS(a) > .5625f || MD_FABS(b) > .5625f) return NAN;
        const J alpha(a, -2.f*kh2, 2.f*a), beta(b, -2.f*kh2, 2.f*b);
        const J sp = group_sinc(alpha), sq = group_sinc(beta);
        const J dp = group_cosine_offset(alpha, sp.value), dq = group_cosine_offset(beta, sq.value);
        const J cp = one + dp, cq = one + dq;
        const J depth(kh, -kh, kh), w = depth*sp, y = depth*sq, x = pp*w, z = qq*y;
        const VarOut<J> products{w, cp, one, cp*cq, cp*y, cp*z, cq*w, cq*x, x*y, x*z, w*y, w*z};
        const T g1 = T(m.twice_vs2[j])*inverse_speed2, ir = T(m.irho[j]);
        const J gamma(g1, -2.f*g1);
        J next[5];
        const J loss = -(dp + dq + dp*dq);
        dunkin_apply_fast<J, true>(one, gamma, gamma, J(T(m.rho[j])), products, J(ir), J(ir*ir), e, next, loss);
        if (j % 8 == 0) {
            T amplitude = 0.f;
            #pragma unroll
            for (int i = 0; i < 5; ++i) amplitude = MD_FMAX(amplitude, MD_FABS(next[i].value));
            const T factor = amplitude > 0x1p32f ? 0x1p-32f : amplitude < 0x1p-32f ? 0x1p32f : 1.f;
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                next[i] = J(next[i].value*factor, next[i].dc*factor, next[i].dw*factor);
            }
        }
        #pragma unroll
        for (int i = 0; i < 5; ++i) e[i] = next[i];
    }
    const double a = e[0].dc, b = e[0].dw, denominator = a+b;
    const double u = c*(a/denominator);
    // The independently resolved phase root must also be consistent with
    // the derivative recurrence. Retain the stencil for poorly conditioned ratios.
    constexpr double root_error = sizeof(T) == 4 ? 1e-6 : 1e-9;
    if (std::isfinite(u) && u > 0. && fabs(denominator) > .05*(fabs(a)+fabs(b))
        && fabs(e[0].value) <= root_error*fabs(a)) return u;
    return NAN;
}

}  // namespace md
