// Mode-0 starting bounds follow disba 0.7.0 getc/gtsolh.
// Copyright (c) 2020 Keurfon Luu. See experimental/disba_policy/DISBA_LICENSE.txt.
// CPS surf96: D. R. Russell and R. B. Herrmann, Saint Louis University (1986, 1991).
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include "profile_eval.cuh"

namespace disba_scan {

template<class Profile>
__device__ inline double scan_floor(const Profile &m, double &maximum) {
    double slowest = std::numeric_limits<double>::infinity();
    int index = -1;
    bool liquid = false;
    maximum = 0.;
    for (int i=0; i<m.L; ++i) {
        maximum = std::max(maximum, m.vs[i]);
        if (m.vs[i] > .01 && m.vs[i] < slowest) {
            slowest = m.vs[i];
            index = i;
            liquid = false;
        } else if (m.vs[i] < .01 && m.vp[i] < slowest) {
            slowest = m.vp[i];
            index = i;
            liquid = true;
        }
    }
    if (index < 0) return NAN;
    if (liquid) return .9*slowest;
    double c = .95*slowest;
    const double gamma = slowest/m.vp[index];
    for (int i=0; i<5; ++i) {
        const double k = c/slowest, k2 = k*k;
        const double a = std::sqrt(1.-(gamma*k)*(gamma*k)), b = std::sqrt(1.-k2);
        const double residual = (2.-k2)*(2.-k2)-4.*a*b;
        const double tangent = (-4.*(2.-k2)*k+4.*b*gamma*gamma*k/a+4.*a*k/b)/slowest;
        c -= residual/tangent;
    }
    return .9*c;
}

// Near cutoff several crossings can share one scan cell. For nonzero signed
// brackets, v0.7.0's interpolation check falls back to interval halving.
// Use those updates to select the same sub-bracket before tight refinement.
template<class Profile>
__device__ inline double refine_cutoff(const Profile &medium, double omega, double a, double b,
                            double fa, double fb, int &evaluations) {
    for (int i=1; i<99; ++i) {
        const double c = .5*(a+b);
        const double fc = md::evaluate(medium, omega, c);
        ++evaluations;
        if (!std::isfinite(fc)) return NAN;
        if (fc == 0.) return c;
        if ((fc < 0.) != (fa < 0.)) {
            b = c;
            fb = fc;
        } else {
            a = c;
            fa = fc;
        }
        if (std::abs(a-b) <= 1e-6*a) break;
    }
    if (a < b) return md::refine_root(medium, omega, a, b, fa, fb, 1e-10, evaluations);
    return md::refine_root(medium, omega, b, a, fb, fa, 1e-10, evaluations);
}

}  // namespace disba_scan
