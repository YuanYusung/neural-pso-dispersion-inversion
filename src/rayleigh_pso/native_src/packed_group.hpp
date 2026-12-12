// Implicit differentiation of the signed Dunkin equation, following modisp.
#pragma once

#include "group_stencil.hpp"
#include "group_derivatives.cuh"

namespace packed_group {

constexpr int layers = md::PackedProfile::L;

struct Trace {
    md::PackedProfile medium;
    double ivp[layers], ivs[layers], vs2[layers], irho[layers], irho2[layers];
    double ka[layers], kb[layers], gammk[layers];
    double prepared_omega = 0.;

    explicit Trace(const double *model) :
        medium{{model+1, 4}, {model+2, 4}, {model+3, 4}, ka, kb, gammk, irho, irho2
#ifdef RAYLEIGH_SHEN_2016
               , {model, 4}
#endif
        } {
        for (int j=0; j<layers; ++j) {
            const double vs = medium.vs[j];
            ivp[j] = 1./medium.vp[j];
            ivs[j] = 1./vs;
            vs2[j] = 2.*vs*vs;
            irho[j] = 1./medium.rho[j];
            irho2[j] = irho[j]*irho[j];
        }
    }

    void prepare(double omega) {
        if (omega == prepared_omega) return;
        prepared_omega = omega;
        const double inv = 1./omega, inv2 = inv*inv;
        for (int j=0; j<layers; ++j) {
            ka[j] = omega*ivp[j];
            kb[j] = omega*ivs[j];
            gammk[j] = inv2*vs2[j];
        }
    }

    double evaluate(double omega, double c) const {
        return md::evaluate_packed<true>(medium, omega, c);
    }
};

inline double polish(Trace &trace, double omega, double c, int &evaluations) {
    const double cutoff = trace.medium.vs[layers-1];
    const double maximum = std::nextafter(cutoff, 0.);
    if (!(std::isfinite(c) && c > 0. && c < maximum)) return NAN;
    trace.prepare(omega);
    double radius = 2e-6*c;
    for (int i=0; i<10; ++i, radius*=2.) {
        const double lo = c-radius, hi = std::min(c+radius, maximum);
        const double fl = md::evaluate(trace.medium, omega, lo);
        const double fh = md::evaluate(trace.medium, omega, hi);
        evaluations += 2;
        if (std::isfinite(fl) && std::isfinite(fh)) {
            if (fl == 0.) return lo;
            if (fh == 0.) return hi;
            if (std::signbit(fl) != std::signbit(fh)) {
                return md::refine_root(trace.medium, omega, lo, hi, fl, fh, 1e-10, evaluations);
            }
        }
    }
    return NAN;
}

inline Stencil sample(Trace &trace, double omega, double c, double hc, double hw) {
    trace.prepare(omega);
    const double cp = trace.evaluate(omega, c*std::exp(hc));
    const double cm = trace.evaluate(omega, c*std::exp(-hc));
    const double plus = omega*std::exp(hw), minus = omega*std::exp(-hw);
    trace.prepare(plus);
    const double wp = trace.evaluate(plus, c);
    trace.prepare(minus);
    return {cp, cm, wp, trace.evaluate(minus, c)};
}

inline double velocity(Trace &trace, double omega, double c, int &evaluations) {
    const double cutoff = trace.medium.vs[layers-1];
    if (!(std::isfinite(c) && c > 0. && c < cutoff)) return NAN;
    double hc = std::min(1e-3, .2*std::log1p((cutoff-c)/c)), hw = 1e-3;
    if (!(hc > 64.*DBL_EPSILON)) return NAN;
    // Both entry points provide a tightly refined physical root.
    // The fine stencil becomes the coarse stencil when a retry is needed.
    Stencil coarse = sample(trace, omega, c, hc, hw);
    evaluations += 4;
    for (int i=0; i<5; ++i) {
        const auto fine = sample(trace, omega, c, .5*hc, .5*hw);
        evaluations += 4;
        const double u = velocity_from_stencils(coarse, fine, c, hc, hw);
        if (std::isfinite(u)) return u;
        hc *= .5;
        hw *= .5;
        coarse = fine;
        if (!(hc > 64.*DBL_EPSILON)) break;
    }
    return NAN;
}
inline double analytic_velocity(const Trace &trace, double omega, double c, int &evaluations) {
    if (!(c > 0. && c < .98*trace.medium.vs[layers-1] && omega >= 1e-4)) return NAN;
    const md::WindowProfile profile{
        trace.medium.rho, {trace.ivp, 1}, {trace.ivs, 1}, {trace.vs2, 1}, {trace.irho, 1},
#ifdef RAYLEIGH_SHEN_2016
        trace.medium.h,
#endif
    };
    ++evaluations;
    return md::analytic_group(profile, omega, c);
}

template<bool refine_phase, bool analytic = false>
int run(const double *models, const double *periods, const double *phase,
        double *group, int *evaluations, int batch, int count, int workers) {
    if (batch < 1 || count < 1 || workers < 1) return 1;
    #pragma omp parallel for num_threads(std::min(batch, workers)) schedule(static)
    for (int row=0; row<batch; ++row) {
        Trace trace(models+static_cast<std::size_t>(row)*4*layers);
        for (int j=0; j<count; ++j) {
            const auto slot = static_cast<std::size_t>(row)*count+j;
            evaluations[slot] = 0;
            const double omega = md::two_pi<double>()/periods[j];
            double c = phase[slot];
            if constexpr (refine_phase) c = polish(trace, omega, c, evaluations[slot]);
            if constexpr (analytic) {
                group[slot] = analytic_velocity(trace, omega, c, evaluations[slot]);
                if (std::isfinite(group[slot])) continue;
            }
            group[slot] = velocity(trace, omega, c, evaluations[slot]);
        }
    }
    return 0;
}
}  // namespace packed_group

extern "C" int run_packed_group(const double *models, const double *periods, const double *phase,
                                 double *group, int *evaluations, int batch, int count, int workers) {
    return packed_group::run<false>(models, periods, phase, group, evaluations, batch, count, workers);
}

extern "C" int run_packed_group_polished(const double *models, const double *periods, const double *phase,
                                          double *group, int *evaluations, int batch, int count, int workers) {
    return packed_group::run<true>(models, periods, phase, group, evaluations, batch, count, workers);
}


extern "C" int run_packed_group_analytic(const double *models, const double *periods, const double *phase,
                                          double *group, int *evaluations, int batch, int count, int workers) {
    return packed_group::run<false, true>(models, periods, phase, group, evaluations, batch, count, workers);
}

extern "C" int run_packed_group_polished_analytic(const double *models, const double *periods, const double *phase,
                                                  double *group, int *evaluations, int batch, int count, int workers) {
    return packed_group::run<true, true>(models, periods, phase, group, evaluations, batch, count, workers);
}
