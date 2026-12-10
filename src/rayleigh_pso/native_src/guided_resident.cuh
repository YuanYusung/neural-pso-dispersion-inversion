#pragma once

namespace {

struct ResidentWork {
    const double *models, *periods, *center, *width, *radii, *prior, *motion;
    const unsigned char *requested;
    DisbaCell *output, *trials;
    double *constants, *certified, *floor_values, *tangent;
    int *queue, *queue_size;
    unsigned char *first, *later;
    int batch, count;
};

__device__ md::OrderedProfile ordered_profile(const ResidentWork &w, int row) {
    const int field = w.batch * md::OrderedProfile::L;
    return {{w.models + row, w.batch}, {w.models + field + row, w.batch},
            {{w.models + 2 * field + row, w.batch}, {w.constants + row, w.batch},
             {w.constants + field + row, w.batch}, {w.constants + 2 * field + row, w.batch},
             {w.constants + 3 * field + row, w.batch}}};
}

__global__ void select_resident_rows(ResidentWork w) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= w.batch) return;
    const int offset = row * w.count;
    const double motion = w.prior ? w.motion[row] : 0.;
    double previous_change = NAN;
    bool complete = w.prior != nullptr;
    w.first[row] = no_window;
    w.floor_values[row] = NAN;
    for (int j = 0; j < w.count; ++j) {
        const int slot = offset + j;
        if (!w.prior) w.trials[slot] = DisbaCell{};
        const double root = w.trials[slot].root;
        const double change = w.prior ? root - w.prior[slot] : NAN;
        const bool close = fabs(change) <= fmin(.018, .002 + 2. * motion);
        const bool accept = close && (!isfinite(previous_change) ||
            fabs(change - previous_change) <= fmin(.008, .001 + motion));
        previous_change = close ? change : NAN;
        w.certified[slot] = accept ? root : NAN;
        w.later[slot] = no_window;
        if (!accept) w.tangent[slot] = NAN;
        complete &= accept && w.requested[slot];
    }
    if (complete) {
        w.first[row] = window_accepted;
        for (int j = 0; j < w.count; ++j) {
            const int slot = offset + j;
            w.output[slot] = w.trials[slot];
            w.later[slot] = window_accepted;
        }
    } else {
        w.queue[atomicAdd(w.queue_size, 1)] = row;
    }
}

// Subwarps check consecutive velocities on the original ordered grid. Only
// the earliest signed interval in a tile may supply the first physical root.
__global__ void seed_resident_first(ResidentWork w) {
    constexpr int lanes = 8;
    const int lane = threadIdx.x % lanes;
    const int group = threadIdx.x / lanes;
    const int item = blockIdx.x * (blockDim.x / lanes) + group;
    if (item >= *w.queue_size) return;
    const int row = w.queue[item], slot = row * w.count;
    if (isfinite(w.certified[slot]) || !w.requested[slot]) return;
    const int warp_base = lanes * (group % (32 / lanes));
    const unsigned mask = 0xffu << warp_base;
    const auto profile = ordered_profile(w, row);
    const double omega = md::two_pi<double>() / w.periods[0];
    double floor = NAN, maximum = NAN, fa = NAN, root = NAN;
    bool failed = false;
    if (!lane) {
        auto &trace = w.trials[slot];
        floor = disba_scan::scan_floor(profile, maximum);
        if (floor > 0. && floor < maximum) {
            fa = md::evaluate(profile, omega, floor);
            ++trace.scan_calls;
            w.floor_values[row] = fa;
            if (fa == 0.) {
                root = floor;
            } else if (isfinite(fa) && isfinite(w.center[slot]) && w.width[slot] > 0.) {
                const double half_width = 1.5 * w.width[slot];
                if (w.radii && w.radii[slot] > 0. && w.radii[slot] + .002 < half_width) {
                    root = first_window_root(profile, omega, floor, fa, maximum, w.center[slot],
                                             w.radii[slot], trace, nullptr, nullptr);
                }
                if (!isfinite(root)) {
                    root = first_window_root(profile, omega, floor, fa, maximum, w.center[slot],
                                             half_width, trace, nullptr, nullptr);
                }
            }
        }
    }
    root = __shfl_sync(mask, root, 0, lanes);
    if (isfinite(root)) {
        if (!lane) w.certified[slot] = root;
        return;
    }
    floor = __shfl_sync(mask, floor, 0, lanes);
    maximum = __shfl_sync(mask, maximum, 0, lanes);
    fa = __shfl_sync(mask, fa, 0, lanes);
    if (!isfinite(fa)) return;
    double a = floor;
    auto &trace = w.trials[slot];
    while (a < maximum + disba_dc) {
        const double b = a + (lane + 1) * disba_dc;
        const bool evaluate = a + lane * disba_dc < maximum + disba_dc;
        const double fb = evaluate ? md::evaluate(profile, omega, b) : NAN;
        const unsigned active = __ballot_sync(mask, evaluate) & mask;
        const unsigned changes = __ballot_sync(mask, evaluate &&
            (!isfinite(fb) || fb == 0. || (fa < 0.) != (fb < 0.))) & mask;
        if (!lane) trace.scan_calls += __popc(active);
        if (changes) {
            const int selected = __ffs(changes) - 1 - warp_base;
            const double upper_value = __shfl_sync(mask, fb, selected, lanes);
            const int lower_lane = selected > 0 ? selected - 1 : 0;
            const double lower_value = __shfl_sync(mask, fb, lower_lane, lanes);
            if (!lane) {
                if (isfinite(upper_value)) {
                    root = refine_disba_bracket(profile, omega, a + selected * disba_dc,
                                                 a + (selected + 1) * disba_dc,
                                                 selected ? lower_value : fa, upper_value,
                                                 NAN, NAN, trace, nullptr);
                    failed = !(isfinite(root) && root <= maximum);
                }
                if (failed) w.floor_values[row] = INFINITY;
                else if (isfinite(root)) w.certified[slot] = root;
            }
            return;
        }
        if (__popc(active) < lanes) break;
        fa = __shfl_sync(mask, fb, lanes - 1, lanes);
        a += lanes * disba_dc;
    }
    if (!lane) w.floor_values[row] = INFINITY;
}

constexpr int ordered_lanes = 4;

__device__ double resident_scan(const md::OrderedProfile &profile, double omega, double a, double fa,
                                double step, double floor, double maximum, double center, double width,
                                int lane, int warp_base, unsigned mask, DisbaCell &cell) {
    // Try the adjacent interval on its own. Wider scans evaluate consecutive
    // positions in tiles, retaining the first crossing in the search direction.
    bool first_tile = true;
    while (a < maximum + disba_dc) {
        if (fa == 0.) return a;
        const bool try_lane = !first_tile || lane == 0;
        const double start = a + lane * step, b = a + (lane + 1) * step;
        const bool at_floor = try_lane && b <= floor;
        const bool active = try_lane && !at_floor && start < maximum + disba_dc && b != start;
        const double fb = active ? md::evaluate(profile, omega, b) : NAN;
        const unsigned evaluated = __ballot_sync(mask, active) & mask;
        const unsigned stop = __ballot_sync(mask, at_floor ||
            (active && (!isfinite(fb) || fb == 0. || (fa < 0.) != (fb < 0.)))) & mask;
        if (!lane) cell.scan_calls += __popc(evaluated);
        if (stop) {
            const int k = __ffs(stop) - 1 - warp_base;
            const double high = a + (k + 1) * step;
            if (high <= floor) {
                double v = NAN;
                if (!lane) {
                    v = md::evaluate(profile, omega, floor);
                    ++cell.scan_calls;
                }
                fa = __shfl_sync(mask, v, 0, ordered_lanes);
                if (!isfinite(fa)) return NAN;
                a = floor;
                step = disba_dc;
                first_tile = true;
                continue;
            }
            const double upper = __shfl_sync(mask, fb, k, ordered_lanes);
            const double lower = __shfl_sync(mask, fb, k ? k - 1 : 0, ordered_lanes);
            if (!isfinite(upper)) return NAN;
            double root = NAN;
            if (!lane) {
                root = refine_disba_bracket(profile, omega, a + k * step, high,
                                             k ? lower : fa, upper, center, width, cell, nullptr);
                if (root > maximum) root = NAN;
            }
            return __shfl_sync(mask, root, 0, ordered_lanes);
        }
        const int count = first_tile ? 1 : ordered_lanes;
        if (__popc(evaluated) < count) return NAN;
        fa = __shfl_sync(mask, fb, count - 1, ordered_lanes);
        a += count * step;
        first_tile = false;
    }
    return NAN;
}

__global__ void finish_resident_rows(ResidentWork w) {
    const int lane = threadIdx.x % ordered_lanes, group = threadIdx.x / ordered_lanes;
    const int item = blockIdx.x * (blockDim.x / ordered_lanes) + group;
    if (item >= *w.queue_size) return;
    const int warp_base = ordered_lanes * (group % (32 / ordered_lanes));
    const unsigned mask = 0xfu << warp_base;
    const int row = w.queue[item], offset = row * w.count;
    auto *cells = w.output + offset;
    for (int j = lane; j < w.count; j += ordered_lanes) cells[j] = DisbaCell{};
    __syncwarp(mask);
    if (!isinf(w.floor_values[row])) {
        const auto profile = ordered_profile(w, row);
        double maximum = NAN, floor = NAN;
        if (!lane) floor = disba_scan::scan_floor(profile, maximum);
        floor = __shfl_sync(mask, floor, 0, ordered_lanes);
        maximum = __shfl_sync(mask, maximum, 0, ordered_lanes);
        double previous = NAN, initial_sign = w.floor_values[row];
        int previous_index = -1;
        for (int j = 0; j < w.count && floor > 0. && floor < maximum; ++j) {
            const int slot = offset + j;
            if (!w.requested[slot]) continue;
            auto &cell = cells[j];
            const double omega = md::two_pi<double>() / w.periods[j];
            const bool first = previous_index < 0;
            double root = w.certified[slot];
            if (first && !isfinite(initial_sign)) {
                if (!lane) {
                    initial_sign = md::evaluate(profile, omega, floor);
                    ++cell.scan_calls;
                }
                initial_sign = __shfl_sync(mask, initial_sign, 0, ordered_lanes);
                if (!isfinite(initial_sign)) break;
            }
            const int prior_slot = offset + previous_index;
            if (!first && !(isfinite(root) && w.prior &&
                fabs((root - previous) - (w.prior[slot] - w.prior[prior_slot])) <= .008)) root = NAN;
            const double center = w.center[slot], width = w.width[slot];
            if (!lane) {
                if (isfinite(root)) {
                    if (first) w.first[row] = window_accepted;
                    else w.later[slot] = window_accepted;
                } else if (!first && w.periods[j] <= 1.35 * w.periods[previous_index] &&
                           isfinite(center) && isfinite(w.center[prior_slot]) && width > 0. &&
                           w.width[prior_slot] > 0. && fabs(previous - w.center[prior_slot]) <= 2. * w.width[prior_slot]) {
                    const double predicted = previous + center - w.center[prior_slot];
                    const double min_radius = j == previous_index + 1 ? 2e-7 : .001;
                    const double radius = w.radii ? fmin(.025, fmax(min_radius, w.radii[slot]))
                                                  : fmin(.025, fmax(.0125, .8 * width));
                    root = predicted_disba_root(profile, omega, floor, initial_sign, previous,
                                                 predicted, radius, cell, w.later[slot], nullptr);
                    if (isfinite(root)) w.later[slot] = window_accepted;
                }
            }
            root = __shfl_sync(mask, root, 0, ordered_lanes);
            if (!isfinite(root)) {
                const double a = first ? floor : previous - 1.5 * disba_dc;
                if (!(a > 0.)) break;
                double fa = initial_sign;
                if (!first) {
                    if (!lane) {
                        fa = md::evaluate(profile, omega, a);
                        ++cell.scan_calls;
                    }
                    fa = __shfl_sync(mask, fa, 0, ordered_lanes);
                }
                if (!isfinite(fa)) break;
                const double step = !first && fa != 0. && initial_sign != 0. &&
                    (fa < 0.) != (initial_sign < 0.) ? -disba_dc : disba_dc;
                root = resident_scan(profile, omega, a, fa, step, floor, maximum, first ? NAN : center,
                                     first ? NAN : width, lane, warp_base, mask, cell);
                if (!isfinite(root)) break;
            }
            if (!lane) cell.root = root;
            previous = root;
            previous_index = j;
        }
    }
    __syncwarp(mask);
    for (int j = lane; j < w.count; j += ordered_lanes) {
        const int slot = offset + j;
        const auto &trial = w.trials[slot];
        cells[j].scan_calls += trial.scan_calls;
        cells[j].refine_calls += trial.refine_calls;
        cells[j].window_probes += trial.window_probes;
        if (cells[j].root != trial.root) w.tangent[slot] = NAN;
    }
}

__device__ double sampled_region(const double *samples, double fraction) {
    const double q = fmin(1., fmax(0., fraction)) * 59.;
    const int lo = min(int(q), 58);
    return samples[lo] + (q - lo) * (samples[lo + 1] - samples[lo]);
}

__global__ void pack_device_profile(const double *params, const double *crust, const double *mantle,
                                    double *models, int batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, field = batch * md::OrderedProfile::L;
    if (idx >= field) return;
    const int row = idx % batch, layer = idx / batch;
    const double *p = params + 13 * row;
    const double z = .5 * layer, moho = p[1] + p[3];
    double v;
    if (z <= p[1]) v = p[0] + (p[2] - p[0]) * (z / p[1]);
    else if (z <= moho) v = sampled_region(crust + 60 * row, (z - p[1]) / p[3]);
    else v = sampled_region(mantle + 60 * row, (z - moho) / (150. - moho));
    models[idx] = z < 120. ? .9409 + v * (2.0947 + v * (-.8206 + v * (.2683 - .0251 * v))) : 1.789 * v;
    models[field + idx] = v;
    models[2 * field + idx] = z < 120. ? 1.22679 + v * (1.53201 + v * (-.83668 + v * (.20673 - .01656 * v)))
                                     : 3.42 + (v - 4.5) / 4.5;
}

}  // namespace

extern "C" int pack_elastic_profiles_device(const double *params, const double *crust, const double *mantle,
                                             double *models, int batch, cudaStream_t stream) {
    if (batch < 1) return cudaErrorInvalidValue;
    const int layers = md::OrderedProfile::L * batch;
    pack_device_profile<<<(layers + 127) / 128, 128, 0, stream>>>(params, crust, mantle, models, batch);
    return cudaGetLastError();
}

extern "C" int run_guided_resident(const double *models, const double *periods, const unsigned char *requested,
                                   const double *center, const double *width, const double *radii,
                                   const double *guess, const double *limit, const double *spacing,
                                   const double *prior, const double *motion, const double *previous_tangent,
                                   void *output, void *trial, double *next_tangent, double *constants,
                                   double *certified, double *floor_values, int *queue, int *queue_size,
                                   unsigned char *first, unsigned char *later, int batch, int count, int threads,
                                   cudaStream_t stream) {
    if (batch < 1 || count < 1 || (threads != 32 && threads != 64)) return cudaErrorInvalidValue;
    const int layers = md::OrderedProfile::L * batch, slots = batch * count;
    const auto status = cudaMemsetAsync(queue_size, 0, sizeof(int), stream);
    if (status != cudaSuccess) return status;
    const ResidentWork work{models, periods, center, width, radii, prior, motion, requested,
                            static_cast<DisbaCell *>(output), static_cast<DisbaCell *>(trial),
                            constants, certified, floor_values, next_tangent, queue, queue_size,
                            first, later, batch, count};
    prepare_local_layers<<<(layers + 127) / 128, 128, 0, stream>>>(models, constants, layers);
    if (prior) {
        solve_local_periods<true><<<(slots + threads - 1) / threads, threads, 0, stream>>>(
            models, constants, periods, guess, limit, work.trials, batch, count, spacing, previous_tangent, next_tangent);
    }
    select_resident_rows<<<(batch + 127) / 128, 128, 0, stream>>>(work);
    seed_resident_first<<<(batch + 7) / 8, 64, 0, stream>>>(work);
    const int groups = threads / ordered_lanes;
    finish_resident_rows<<<(batch + groups - 1) / groups, threads, 0, stream>>>(work);
    return cudaGetLastError();
}
