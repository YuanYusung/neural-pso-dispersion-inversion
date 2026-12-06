#include "disba_scan_packed.cuh"

namespace {
struct DisbaCell {
    double root = NAN;
    int scan_calls = 0;
    int refine_calls = 0;
    int window_probes = 0;
    int window_tightened = 0;
};

enum FirstWindow : unsigned char { no_window, window_failed, window_accepted };
constexpr double disba_dc = .005;

__device__ double refine_disba_bracket(const md::PackedProfile &medium, double omega, double a, double b,
                            double fa, double fb, double center, double width, DisbaCell &cell) {
    if (fa == 0.) return a;
    if (fb == 0.) return b;
    const double cutoff = medium.vs[medium.L-1];
    if ((a < cutoff) != (b < cutoff))
        return disba_scan::refine_cutoff(medium, omega, a, b, fa, fb, cell.refine_calls);
    if (b < a) {
        const double old_a = a, old_fa = fa;
        a = b;
        fa = fb;
        b = old_a;
        fb = old_fa;
    }
    // At continued periods a hint only tightens an already signed bracket.
    if (std::isfinite(center) && std::isfinite(width) && width > 0.) {
        const double low = center-width, high = center+width;
        const double margin = .25*(b-a);
        const bool trim_left = low > a+margin && low < b-margin;
        const bool trim_right = high > a+margin && high < b-margin;
        if (trim_left || trim_right) {
            const double x = trim_left ? low : high;
            const double fx = md::evaluate(medium, omega, x);
            ++cell.refine_calls;
            ++cell.window_probes;
            if (fx == 0.) return x;
            if (std::isfinite(fx) && (fx < 0.) == ((trim_left ? fa : fb) < 0.)) {
                if (trim_left) {
                    a = x;
                    fa = fx;
                } else {
                    b = x;
                    fb = fx;
                }
                ++cell.window_tightened;
            }
        }
    }
    return md::refine_root(medium, omega, a, b, fa, fb, 1e-10, cell.refine_calls);
}

__device__ double first_window_root(const md::PackedProfile &medium, double omega, double floor, double floor_value,
                         double maximum, double center, double width, DisbaCell &cell) {
    double a = fmax(floor, center-width);
    const double upper = fmin(maximum, center+width);
    if (!(a < upper && upper < medium.vs[medium.L-1]) || floor_value == 0.) return NAN;

    auto probe = [&](double speed) {
        ++cell.scan_calls;
        ++cell.window_probes;
        return md::evaluate(medium, omega, speed);
    };
    const bool lower_sign = floor_value < 0.;
    double fa = a == floor ? floor_value : probe(a);
    if (!std::isfinite(fa) || (fa != 0. && ((fa < 0.) != lower_sign))) return NAN;
    const double upper_value = probe(upper);
    if (!std::isfinite(upper_value) || (upper_value != 0. && ((upper_value < 0.) == lower_sign))) return NAN;

    // Detect a skipped low-side crossing on a sparse grid before taking a window.
    // The full 5 m/s search is used when this check detects an earlier crossing.
    constexpr int lower_probes = 8;
    for (int i=1; i<=lower_probes && a > floor; ++i) {
        const double c = floor+(a-floor)*(static_cast<double>(i)/(lower_probes+1));
        const double v = probe(c);
        if (!std::isfinite(v) || v == 0. || ((v < 0.) != lower_sign)) return NAN;
    }
    if (fa == 0.) return a;
    while (a < upper) {
        const double b = fmin(upper, a+disba_dc);
        if (a == b) return NAN;
        const double fb = b == upper ? upper_value : probe(b);
        if (!std::isfinite(fb)) return NAN;
        if (fb == 0. || ((fa < 0.) != (fb < 0.))) {
            return refine_disba_bracket(medium, omega, a, b, fa, fb, NAN, NAN, cell);
        }
        a = b;
        fa = fb;
    }
    return NAN;
}

__device__ double predicted_disba_root(const md::PackedProfile &medium, double omega, double floor, double initial_sign,
                            double previous, double prediction, double radius, DisbaCell &cell,
                            unsigned char &state) {
    const double ceiling = .99*medium.vs[medium.L-1];
    if (!(floor < prediction && prediction < ceiling && previous < ceiling)
        || std::abs(prediction-previous) > .16 || initial_sign == 0.) return NAN;
    state = window_failed;
    auto probe = [&](double c) {
        ++cell.scan_calls;
        ++cell.window_probes;
        return md::evaluate(medium, omega, c);
    };
    const bool lower_sign = initial_sign < 0.;
    double a = prediction, fa = probe(a);
    if (!std::isfinite(fa)) return NAN;
    if (fa == 0.) return a;
    const double direction = (fa < 0.) == lower_sign ? 1. : -1.;
    const double distances[] = {radius, .025};
    for (const double distance : distances) {
        const double b = a+direction*distance;
        if (!(b > floor && b < ceiling)) break;
        const double fb = probe(b);
        if (!std::isfinite(fb)) break;
        if (fb == 0. || ((fa < 0.) != (fb < 0.))) {
            return refine_disba_bracket(medium, omega, a, b, fa, fb, NAN, NAN, cell);
        }
        a = b;
        fa = fb;
    }
    return NAN;
}

__device__ void solve_disba_row(md::PackedProfile medium, const double *periods, const unsigned char *requested,
                     const double *center, const double *width, int count, DisbaCell *out,
                     unsigned char *first_window, unsigned char *later_window, const double *radii) {
    double maximum;
    const double floor = disba_scan::scan_floor(medium, maximum);
    if (!(floor > 0. && floor < maximum)) return;
    double ka[md::PackedProfile::L], kb[md::PackedProfile::L], gammk[md::PackedProfile::L];
    medium.ka = ka;
    medium.kb = kb;
    medium.gammk = gammk;
    double irho[md::PackedProfile::L], irho2[md::PackedProfile::L], ivp[md::PackedProfile::L], ivs[md::PackedProfile::L];
    constexpr bool prepared = true;
    if (prepared) {
        // Reuse the existing prepared FP64 Dunkin contraction for guided solves.
        for (int l=0; l<medium.L; ++l) {
            irho[l] = 1./medium.rho[l];
            irho2[l] = irho[l]*irho[l];
            ivp[l] = 1./medium.vp[l];
            ivs[l] = medium.vs[l] == 0. ? 0. : 1./medium.vs[l];
        }
        medium.irho = irho;
        medium.irho2 = irho2;
    }
    double previous = NAN, initial_sign = 0.;
    int previous_index = -1;
    for (int j=0; j<count; ++j) {
        if (!requested[j]) continue;
        const double omega = md::two_pi<double>()/periods[j];
        const double coefficient_omega = fmax(omega, 1e-4);
        if (prepared && std::isfinite(coefficient_omega)) {
            const double inverse_omega = 1./coefficient_omega;
            for (int l=0; l<medium.L; ++l) {
                ka[l] = coefficient_omega*ivp[l];
                kb[l] = coefficient_omega*ivs[l];
                const double z = medium.vs[l]*inverse_omega;
                gammk[l] = 2.*z*z;
            }
        } else {
            for (int l=0; l<medium.L; ++l) {
                ka[l] = coefficient_omega/medium.vp[l];
                kb[l] = medium.vs[l] == 0. ? 0. : coefficient_omega/medium.vs[l];
                const double z = medium.vs[l]/coefficient_omega;
                gammk[l] = 2.*z*z;
            }
        }
        auto &cell = out[j];
        const bool first = !std::isfinite(previous);
        if (later_window && center && !first && periods[j] <= 1.35*periods[previous_index]
            && std::isfinite(center[j]) && std::isfinite(center[previous_index])
            && std::isfinite(width[j]) && width[j] > 0. && std::isfinite(width[previous_index])
            && width[previous_index] > 0. && std::abs(previous-center[previous_index]) <= 2.*width[previous_index]) {
            // Apply the network's predicted speed increment to the actual
            // preceding root. Earlier solved periods provide the correction.
            const double predicted = previous+center[j]-center[previous_index];
            const double radius = radii ? fmin(.025, fmax(.001, radii[j]))
                : fmin(.025, fmax(.0125, .8*width[j]));
            const double root = predicted_disba_root(medium, omega, floor, initial_sign, previous,
                                                     predicted, radius, cell, later_window[j]);
            if (std::isfinite(root)) {
                later_window[j] = window_accepted;
                previous_index = j;
                previous = cell.root = root;
                continue;
            }
        }
        double a = first ? floor : previous - 1.5*disba_dc;
        if (!(a > 0.)) return;
        double fa = md::evaluate(medium, omega, a);
        ++cell.scan_calls;
        if (!std::isfinite(fa)) return;
        if (first) {
            initial_sign = fa;
            if (first_window && center && std::isfinite(center[j]) && std::isfinite(width[j]) && width[j] > 0.) {
                *first_window = window_failed;
                const double half_width = prepared ? 1.5*width[j] : width[j];
                double root = NAN;
                if (radii && radii[j] > 0. && radii[j]+.002 < half_width) {
                    root = first_window_root(medium, omega, floor, fa, maximum, center[j], radii[j], cell);
                }
                if (!std::isfinite(root)) {
                    root = first_window_root(medium, omega, floor, fa, maximum, center[j], half_width, cell);
                }
                if (std::isfinite(root)) {
                    *first_window = window_accepted;
                    previous = cell.root = root;
                    previous_index = j;
                    continue;
                }
            }
        }
        const bool use_hint = center && (!first || !first_window);
        double step = !first && fa != 0. && initial_sign != 0. && (fa < 0.) != (initial_sign < 0.) ? -disba_dc : disba_dc;
        while (true) {
            if (fa == 0.) {
                cell.root = a;
                break;
            }
            const double b = a+step;
            if (b == a || !std::isfinite(b)) return;
            if (b <= floor) {
                a = floor;
                fa = md::evaluate(medium, omega, a);
                ++cell.scan_calls;
                if (!std::isfinite(fa)) return;
                step = disba_dc;
                continue;
            }
            const double fb = md::evaluate(medium, omega, b);
            ++cell.scan_calls;
            if (!std::isfinite(fb)) return;
            if (fb == 0. || (fa < 0.) != (fb < 0.)) {
                const double root = refine_disba_bracket(medium, omega, a, b, fa, fb,
                    use_hint ? center[j] : NAN, use_hint ? width[j] : NAN, cell);
                if (!std::isfinite(root) || root > maximum) return;
                cell.root = root;
                break;
            }
            a = b;
            fa = fb;
            if (a >= maximum+disba_dc) return;
        }
        previous = cell.root;
        previous_index = j;
    }
}


static_assert(sizeof(DisbaCell) == 24);

__global__ void guided_packed(const double *models, const double *periods,
                              const unsigned char *requested, const double *center,
                              const double *width, const double *radii, DisbaCell *out,
                              unsigned char *first, unsigned char *later, int batch, int count) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= batch) return;
    const size_t offset = static_cast<size_t>(row)*count;
    constexpr int layers = md::PackedProfile::L;
    const size_t field = static_cast<size_t>(batch)*layers;
    const md::PackedProfile model{
        {models+row, batch}, {models+row+field, batch}, {models+row+2*field, batch},
        nullptr, nullptr, nullptr, nullptr, nullptr,
    };
    first[row] = no_window;
    for (int j=0; j<count; ++j) {
        out[offset+j] = DisbaCell{};
        later[offset+j] = no_window;
    }
    solve_disba_row(model, periods, requested+offset, center+offset, width+offset,
                    count, out+offset, first+row, later+offset, radii ? radii+offset : nullptr);
}
}  // namespace

extern "C" int run_guided_packed(const double *models, const double *periods,
                                 const unsigned char *requested, const double *center,
                                 const double *width, const double *radii, void *output,
                                 unsigned char *first, unsigned char *later, int batch, int layers, int count,
                                 int threads, cudaStream_t stream) {
    if (batch < 1 || layers != md::PackedProfile::L || count < 1 ||
        threads < 8 || threads > 256 || (threads & (threads-1))) return cudaErrorInvalidValue;
    auto *out = static_cast<DisbaCell *>(output);
    guided_packed<<<(batch+threads-1)/threads, threads, 0, stream>>>(models, periods, requested,
        center, width, radii, out, first, later, batch, count);
    return cudaGetLastError();
}
