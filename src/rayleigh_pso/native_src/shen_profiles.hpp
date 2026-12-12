#pragma once

namespace shen_profiles {

constexpr int parameters = 14;
constexpr int layers = md::PackedProfile::L;
constexpr double max_depth = 200.;

struct Profile {
    double p[parameters], spline[2][2][4];

    Profile() = default;

    MD_HD Profile(const double *theta, const double *bounds, const double *coefficients) {
        for (int j = 0; j < parameters; ++j) {
            const double low = bounds[2*j];
            p[j] = low + theta[j] * (bounds[2*j+1] - low);
        }
        for (int region = 0; region < 2; ++region) {
            for (int side = 0; side < 2; ++side) {
                for (int power = 0; power < 4; ++power) {
                    const double *weights = coefficients + (side*4 + power)*5;
                    const double *v = p + 4 + region*5;
                    double sum = 0.;
                    for (int j = 0; j < 5; ++j) sum += v[j]*weights[j];
                    spline[region][side][power] = sum;
                }
            }
        }
    }

    MD_HD double sediment(double fraction) const { return p[0] + (p[2] - p[0])*fraction; }

    MD_HD double region(int index, double fraction) const {
        const int side = fraction > .5;
        const auto &a = spline[index][side];
        const double bounded = fraction < 0. ? 0. : fraction > 1. ? 1. : fraction;
        const double t = bounded - .5*side;
        return ((a[0]*t + a[1])*t + a[2])*t + a[3];
    }

    double speed(double z) const {
        const double moho = p[1] + p[3];
        if (z < p[1]) return sediment(z/p[1]);
        if (z < moho) return region(0, (z - p[1])/p[3]);
        return region(1, (z - moho)/(max_depth - moho));
    }
};

MD_HD double interpolate_mantle(double z, const double (&values)[5]) {
    constexpr double depths[] = {35., 77.5, 120., 165., 210.};
    if (z <= depths[0]) return values[0];
    int hi = 1;
    while (hi < 4 && z > depths[hi]) ++hi;
    return values[hi-1] + (z - depths[hi-1]) *
        ((values[hi] - values[hi-1]) / (depths[hi] - depths[hi-1]));
}

struct ElasticLayer {
    double thickness, vp, vs, rho;
};

struct LayerGrid {
    Profile model;
    int ns, nc, nm;
    double moho, hs, hc, hm;

    LayerGrid() = default;

    MD_HD LayerGrid(const double *theta, const double *bounds, const double *coefficients)
        : model(theta, bounds, coefficients) {
        const double sed = model.p[1], crust = model.p[3];
        moho = sed + crust;
        const int sediment_count = int(nearbyint(2.*sed));
        ns = sediment_count > 1 ? sediment_count : 1;
        const int crust_count = int(nearbyint(2.*moho)) - ns;
        nc = crust_count > 1 ? crust_count : 1;
        nm = layers - 1 - ns - nc;
        hs = sed/ns;
        hc = crust/nc;
        hm = (max_depth-moho)/nm;
    }

    MD_HD ElasticLayer layer(int j) const {
        const bool sediment = j < ns && model.p[1] > 0., mantle = j >= ns + nc;
        const double fraction = (j + .5 - ns - nc)/nm;
        const double t = fraction < 1. ? fraction : 1.;
        double v;
        if (sediment) v = model.sediment((j + .5)/ns);
        else if (mantle) v = model.region(1, t);
        else v = model.region(0, (j + .5 - ns)/nc);
        const double thickness = j == layers-1 ? 0. : j < ns ? hs : mantle ? hm : hc;
        if (mantle) {
            constexpr double vs[] = {4.48, 4.49, 4.50, 4.509, 4.5184};
            constexpr double rho[] = {3.32, 3.345, 3.4268, 3.3711, 3.3243};
            const double z = moho + (max_depth - moho)*t;
            const double ref = interpolate_mantle(z, vs);
            return {thickness, 1.79*v, v, interpolate_mantle(z, rho) + (v - ref)/ref};
        }
        const double vp = sediment ? 2.*v : .9409 + v*(2.0947 + v*(-.8206 + v*(.2683 - .0251*v)));
        const double rho = 1.22679 + v*(1.53201 + v*(-.83668 + v*(.20673 - .01656*v)));
        return {thickness, vp, v, rho};
    }
};

}  // namespace shen_profiles

#if !defined(__CUDACC__)
extern "C" void pack_shen_layers(const double *theta, const double *bounds, const double *coefficients,
                                 double *output, int batch, int workers) {
    using namespace shen_profiles;
    #pragma omp parallel for num_threads(std::min({batch, workers, 4})) schedule(static)
    for (int row = 0; row < batch; ++row) {
        const LayerGrid grid(theta + row*parameters, bounds, coefficients);
        double *out = output + static_cast<std::size_t>(row)*layers*4;
        for (int j = 0; j < layers; ++j, out += 4) {
            const auto layer = grid.layer(j);
            out[0] = layer.thickness;
            out[1] = layer.vp;
            out[2] = layer.vs;
            out[3] = layer.rho;
        }
    }
}

extern "C" void pack_shen_features(const double *theta, const double *previous, const double *bounds,
                                   const double *coefficients, const double *periods, const double *log_periods,
                                   const double *history, float *features, double *base, double *scale,
                                   int batch, int count, int workers) {
    using namespace shen_profiles;
    constexpr int columns = 2*parameters + 10;
    constexpr double depths[] = {.06, .16, .32, .60}, weights[] = {.15, .35, .35, .15};
    #pragma omp parallel for num_threads(std::min({batch, workers, 4})) schedule(static)
    for (int row = 0; row < batch; ++row) {
        const double *p = theta + row*parameters, *q = previous + row*parameters;
        const Profile current(p, bounds, coefficients), former(q, bounds, coefficients);
        for (int j = 0; j < count; ++j) {
            const auto slot = static_cast<std::size_t>(row)*count + j;
            float *x = features + slot*columns;
            const double c = history[slot], wavelength = c*periods[j];
            double change = 0.;
            for (int k = 0; k < parameters; ++k) {
                x[k] = std::clamp(float(5.*(p[k] - q[k])), -8.f, 8.f);
                x[parameters+k] = float(2.*p[k] - 1.);
            }
            for (int k = 0; k < 4; ++k) {
                const double z = std::clamp(wavelength*depths[k], 0., max_depth);
                const double old = former.speed(z);
                const double relative = (current.speed(z) - old)/std::max(old, 1e-6);
                x[2*parameters+k] = std::clamp(float(8.*relative), -8.f, 8.f);
                x[2*parameters+4+k] = std::clamp(float(old/c - 1.), -8.f, 8.f);
                change += weights[k]*relative;
            }
            x[2*parameters+8] = std::clamp(float(log_periods[j]), -8.f, 8.f);
            x[2*parameters+9] = std::clamp(float((c - 3.5)/1.5), -8.f, 8.f);
            base[slot] = c*(1. + std::clamp(change, -.25, .25));
            scale[slot] = std::max(.015*c, .005);
        }
    }
}
#endif
