#include "optics.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

using optics::Rays;
using optics::Spots;
using optics::State;

namespace {
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
constexpr State limit{25., 25., 1., 1.};
struct Entry { State pose; Spots xy; uint32_t visible, modeled; };

uint32_t all_spots_mask(uint32_t spot_count) {
    return spot_count >= 32u ? 0xffffffffu : ((1u << spot_count) - 1u);
}
State state(const p2f_pose& p) { return {p.ade_deg, p.bde_deg, p.xde_mm, p.yde_mm}; }
p2f_pose output_pose(const State& p) { return {p[0], p[1], p[2], p[3]}; }
bool finite_pose(const State& p) {
    return std::all_of(p.begin(), p.end(), [](double x) { return std::isfinite(x); });
}
double squared_error(const Spots& predicted, const Spots& obs, uint32_t spot_count, uint32_t mask) {
    double sum = 0.;
    for (uint32_t i = 0; i < spot_count; ++i) if (mask & (1u << i)) {
        const double x = 1000. * (predicted[2 * i] - obs[2 * i]);
        const double y = 1000. * (predicted[2 * i + 1] - obs[2 * i + 1]);
        sum += x * x + y * y;
    }
    return sum;
}
bool linear_solve(double a[4][4], double b[4], State& step) {
    for (int j = 0; j < 4; ++j) {
        int pivot = j;
        for (int i = j + 1; i < 4; ++i) if (std::abs(a[i][j]) > std::abs(a[pivot][j])) pivot = i;
        if (!(std::abs(a[pivot][j]) > 1e-24)) return false;
        if (pivot != j) {
            for (int k = j; k < 4; ++k) std::swap(a[pivot][k], a[j][k]);
            std::swap(b[pivot], b[j]);
        }
        for (int i = j + 1; i < 4; ++i) {
            const double factor = a[i][j] / a[j][j];
            for (int k = j + 1; k < 4; ++k) a[i][k] -= factor * a[j][k];
            b[i] -= factor * b[j];
        }
    }
    for (int i = 3; i >= 0; --i) {
        double rhs = b[i];
        for (int k = i + 1; k < 4; ++k) rhs -= a[i][k] * step[k];
        step[i] = rhs / a[i][i];
    }
    return true;
}

// One-sided Jacobi SVD on the actual observed rows. It retains small singular
// directions without first squaring the condition number in J'J.
int uncertainty(const Rays& rays, uint32_t spot_count, uint32_t mask, double bde,
                double noise_nm, double& gaze, double& shift) {
    double j[2 * optics::max_spots][4]{}, v[4][4]{};
    int n = 0;
    for (uint32_t i = 0; i < 2 * spot_count; ++i) if (mask & (1u << (i / 2))) {
        std::copy_n(rays.jac[i], 4, j[n++]);
    }
    for (int i = 0; i < 4; ++i) v[i][i] = 1.;
    for (int sweep = 0; sweep < 20; ++sweep) {
        bool changed = false;
        for (int a = 0; a < 3; ++a) for (int b = a + 1; b < 4; ++b) {
            double aa = 0., bb = 0., ab = 0.;
            for (int r = 0; r < n; ++r) {
                aa += j[r][a] * j[r][a];
                bb += j[r][b] * j[r][b];
                ab += j[r][a] * j[r][b];
            }
            if (std::abs(ab) <= 2e-15 * std::sqrt(aa * bb)) continue;
            const double tau = (bb - aa) / (2. * ab);
            const double t = std::copysign(1., tau) / (std::abs(tau) + std::hypot(1., tau));
            const double c = 1. / std::sqrt(1. + t * t), s = c * t;
            for (int r = 0; r < n; ++r) {
                const double x = j[r][a], y = j[r][b];
                j[r][a] = c * x - s * y;
                j[r][b] = s * x + c * y;
            }
            for (auto& row : v) {
                const double x = row[a], y = row[b];
                row[a] = c * x - s * y;
                row[b] = s * x + c * y;
            }
            changed = true;
        }
        if (!changed) break;
    }
    State sv{}, variance{};
    for (int k = 0; k < 4; ++k) {
        for (int r = 0; r < n; ++r) sv[k] += j[r][k] * j[r][k];
        sv[k] = std::sqrt(sv[k]);
    }
    const double tol = std::max(1e-12, 1e-8 * (*std::max_element(sv.begin(), sv.end())));
    int rank = 0;
    for (double s : sv) rank += s > tol;
    gaze = shift = nan_value;
    if (rank == 4 && noise_nm >= 0.) {
        for (int p = 0; p < 4; ++p) for (int k = 0; k < 4; ++k) {
            const double gain = v[p][k] / sv[k];
            variance[p] += gain * gain;
        }
        const double scale = std::cos(bde * optics::pi / 180.);
        gaze = .001 * noise_nm * std::sqrt(scale * scale * variance[0] + variance[1]);
        shift = .001 * noise_nm * std::sqrt(variance[2] + variance[3]);
    }
    return rank;
}
}  // namespace

struct p2f_tracker {
    p2f_tracker(const optics::Eye& eye, const optics::Rig& r) : cornea(eye), rig(r) {}
    optics::Eye cornea;
    optics::Rig rig;
    std::vector<Entry> grid;
};

namespace {
struct Fit {
    State p{};
    Rays rays{};
    double cost = std::numeric_limits<double>::infinity();
    unsigned iterations = 0;
};

bool refine(const p2f_tracker& t, const Spots& obs, uint32_t mask, const State& start,
            double start_cost_limit, Fit& fit) {
    const uint32_t n_spots = t.rig.spot_count;
    fit.p = start;
    if (!optics::evaluate(t.cornea, t.rig, start, mask, &obs, true, fit.rays)) return false;
    fit.cost = squared_error(fit.rays.xy, obs, n_spots, mask);
    if (fit.cost > start_cost_limit) return false;
    double lambda = 1e-6;
    for (unsigned i = 0; i < 55; ++i) {
        fit.iterations = i + 1;
        double h[4][4]{}, g[4]{};
        for (uint32_t row = 0; row < 2 * n_spots; ++row) if (mask & (1u << (row / 2))) {
            const double residual = 1000. * (fit.rays.xy[row] - obs[row]);
            const auto& j = fit.rays.jac[row];
            for (int a = 0; a < 4; ++a) {
                g[a] += j[a] * residual;
                for (int b = 0; b <= a; ++b) h[a][b] += j[a] * j[b];
            }
        }
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < a; ++b) h[b][a] = h[a][b];
            h[a][a] += lambda * std::max(h[a][a], 1e-12);
        }
        for (int k = 0; k < 4; ++k) {
            if ((fit.p[k] <= -limit[k] && g[k] > 0.) || (fit.p[k] >= limit[k] && g[k] < 0.)) {
                for (int b = 0; b < 4; ++b) h[k][b] = h[b][k] = 0.;
                h[k][k] = 1.; g[k] = 0.;
            }
            g[k] = -g[k];
        }
        State step{}, next{};
        if (!linear_solve(h, g, step)) return false;
        double max_step = 0.;
        for (int k = 0; k < 4; ++k) {
            next[k] = std::clamp(fit.p[k] + optics::pose_unit[k] * step[k], -limit[k], limit[k]);
            max_step = std::max(max_step, std::abs(next[k] - fit.p[k]) / optics::pose_unit[k]);
        }
        if (max_step < 1e-7) return true;
        Rays trial;
        const bool ok = optics::evaluate(t.cornea, t.rig, next, mask, &obs, true, trial);
        const double cost = ok ? squared_error(trial.xy, obs, n_spots, mask)
                               : std::numeric_limits<double>::infinity();
        if (cost < fit.cost) {
            const double improvement = fit.cost - cost;
            fit.p = next; fit.rays = trial; fit.cost = cost;
            if (improvement < 1e-15 * (1. + cost) || cost < 1e-21) return true;
            lambda = std::max(1e-12, lambda * .2);
        } else {
            if (ok && max_step < 1e-5 && cost - fit.cost < 1e-12 * (1. + fit.cost)) return true;
            lambda *= 10.;
            if (lambda > 1e11) return false;
        }
    }
    return false;
}

template<class Pred>
const Entry* nearest_if(const p2f_tracker& t, const Spots& obs, uint32_t mask, double& best,
                        Pred&& accept) {
    const Entry* found = nullptr;
    for (int allow_clipped = 0; allow_clipped <= 1 && !found; ++allow_clipped) {
        for (const auto& entry : t.grid) {
            const uint32_t available = allow_clipped ? entry.modeled : entry.visible;
            if ((available & mask) != mask || !accept(entry)) continue;
            const double cost = squared_error(entry.xy, obs, t.rig.spot_count, mask);
            if (cost < best) { best = cost; found = &entry; }
        }
    }
    return found;
}

const Entry* nearest(const p2f_tracker& t, const Spots& obs, uint32_t mask, double& best,
                     const Entry* other = nullptr) {
    return nearest_if(t, obs, mask, best, [&](const Entry& entry) {
        if (!other) return true;
        const double a = entry.pose[0] - other->pose[0], b = entry.pose[1] - other->pose[1];
        return a * a + b * b >= 25.;
    });
}
}  // namespace

extern "C" {
uint32_t p2f_abi_version(void) { return 2u; }

const char* p2f_status_message(p2f_status s) {
    switch (s) {
    case P2F_OK: return "ok";
    case P2F_BAD_INPUT: return "Invalid corneal model, rig configuration, pose, noise or input buffer.";
    case P2F_INSUFFICIENT_SPOTS: return "Too few visible XY measurements for a four-parameter pose.";
    case P2F_NO_POSE: return "No in-aperture solution constrained all four pose parameters within the search domain.";
    case P2F_RAY_FAILURE: return "A physical chief ray did not converge for this prescription and pose.";
    default: return "Native tracker initialization failed.";
    }
}

void p2f_default_rig(p2f_channel channels_out[8], p2f_rig* rig_out) {
    if (!channels_out || !rig_out) return;
    constexpr double pivot_z = 13.8;
    constexpr double radius = 30.8;
    constexpr double angle_deg = 35.0;
    const double rad = angle_deg * optics::pi / 180.;
    const double s = std::sin(rad), c = std::cos(rad);
    const double z_arm = pivot_z - radius * c;
    constexpr double yde_s8 = 3.617758295882168;
    constexpr double xde_s8 = 3.617758295882;
    constexpr double scale = -5.70370497261885 - 5.83 + 3.2;

    const p2f_channel arms[4] = {
        // Y1: lower -Y arm (Z1 / Z5)
        {{{0., -radius * s, z_arm}, angle_deg, 0., 0.},
         {{0., yde_s8 - radius * s, z_arm}, angle_deg, 0., 0., scale}, 0u},
        // Y2: upper +Y arm (Z2 / Z6)
        {{{0., radius * s, z_arm}, -angle_deg, 0., 0.},
         {{0., -yde_s8 + radius * s, z_arm}, -angle_deg, 0., 0., scale}, 0u},
        // X1: +X arm (Z3 / Z7)
        {{{radius * s, 0., z_arm}, 0., angle_deg, 0.},
         {{-xde_s8 + radius * s, 0., z_arm}, 0., angle_deg, 0., scale}, 0u},
        // X2: -X arm (Z4 / Z8)
        {{{-radius * s, 0., z_arm}, 0., -angle_deg, 0.},
         {{xde_s8 - radius * s, 0., z_arm}, 0., -angle_deg, 0., scale}, 0u},
    };
    for (int i = 0; i < 4; ++i) {
        channels_out[i] = arms[i];
        channels_out[i].posterior = 0u;
        channels_out[i + 4] = arms[i];
        channels_out[i + 4].posterior = 1u;
    }
    rig_out->spot_count = 8u;
    rig_out->channels = channels_out;
}

static p2f_status create_eye(const optics::Eye& c, const p2f_rig* rig_cfg, p2f_tracker** out);

p2f_status p2f_create(const p2f_cornea* model, p2f_tracker** out) {
    if (!model) { if (out) *out = nullptr; return P2F_BAD_INPUT; }
    p2f_channel channels[8]{};
    p2f_rig rig{};
    p2f_default_rig(channels, &rig);
    return create_eye(optics::Eye(*model), &rig, out);
}

p2f_status p2f_create_with_rig(const p2f_cornea* model, const p2f_rig* rig, p2f_tracker** out) {
    if (!model || !rig) { if (out) *out = nullptr; return P2F_BAD_INPUT; }
    return create_eye(optics::Eye(*model), rig, out);
}

p2f_status p2f_create_biconic(const p2f_biconic_cornea* model, p2f_tracker** out) {
    if (!model) { if (out) *out = nullptr; return P2F_BAD_INPUT; }
    p2f_channel channels[8]{};
    p2f_rig rig{};
    p2f_default_rig(channels, &rig);
    return create_eye(optics::Eye(*model), &rig, out);
}

p2f_status p2f_create_biconic_with_rig(const p2f_biconic_cornea* model, const p2f_rig* rig,
                                       p2f_tracker** out) {
    if (!model || !rig) { if (out) *out = nullptr; return P2F_BAD_INPUT; }
    return create_eye(optics::Eye(*model), rig, out);
}

uint32_t p2f_spot_count(const p2f_tracker* t) {
    return t ? t->rig.spot_count : 0u;
}

static p2f_status create_eye(const optics::Eye& c, const p2f_rig* rig_cfg, p2f_tracker** out) {
    if (!out) return P2F_BAD_INPUT;
    *out = nullptr;
    if (!rig_cfg) return P2F_BAD_INPUT;
    optics::Rig rig{};
    if (!optics::build_rig(*rig_cfg, rig)) return P2F_BAD_INPUT;
    for (double v : {c.front_radius_mm, c.front_conic, c.thickness_mm, c.back_radius_mm,
                     c.back_conic, c.index, c.pivot_depth_mm, c.clear_radius_mm, c.front_rx,
                     c.front_kx, c.back_rx, c.back_kx, c.bde_depth}) {
        if (!std::isfinite(v)) return P2F_BAD_INPUT;
    }
    if (c.front_radius_mm <= 0. || c.back_radius_mm <= 0. || c.thickness_mm <= 0. ||
        c.index <= 0. || c.pivot_depth_mm <= 0. || c.clear_radius_mm <= 0. || c.front_rx <= 0. ||
        c.back_rx <= 0. || c.bde_depth <= 0.) return P2F_BAD_INPUT;
    const uint32_t all_spots = all_spots_mask(rig.spot_count);
    try {
        auto t = std::make_unique<p2f_tracker>(c, rig);
        t->grid.reserve(1089);
        for (int a = -25; a <= 25; a += 5) for (int b = -25; b <= 25; b += 5)
            for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) {
                Entry entry{{double(a), double(b), double(x), double(y)}, {}, 0, 0};
                Rays rays;
                if (optics::evaluate(c, rig, entry.pose, all_spots, nullptr, false, rays)) {
                    entry.xy = rays.xy; entry.visible = rays.visible; entry.modeled = all_spots;
                } else {
                    for (uint32_t i = 0; i < rig.spot_count; ++i) {
                        const uint32_t bit = 1u << i;
                        if (optics::evaluate(c, rig, entry.pose, bit, nullptr, false, rays)) {
                            entry.xy[2 * i] = rays.xy[2 * i];
                            entry.xy[2 * i + 1] = rays.xy[2 * i + 1];
                            entry.modeled |= bit;
                            entry.visible |= rays.visible;
                        }
                    }
                }
                if (entry.modeled) t->grid.push_back(entry);
            }
        if (t->grid.empty()) return P2F_RAY_FAILURE;
        *out = t.release();
        return P2F_OK;
    } catch (...) {
        return P2F_INTERNAL_ERROR;
    }
}

void p2f_destroy(p2f_tracker* t) { delete t; }

p2f_status p2f_predict(const p2f_tracker* t, const p2f_pose* p, double* xy, uint32_t* visible) {
    if (!t || !p || !xy || !visible || !finite_pose(state(*p))) return P2F_BAD_INPUT;
    const uint32_t n = t->rig.spot_count;
    const uint32_t all_spots = all_spots_mask(n);
    *visible = 0;
    std::fill_n(xy, 2 * n, nan_value);
    Rays rays;
    if (!optics::evaluate(t->cornea, t->rig, state(*p), all_spots, nullptr, false, rays)) {
        return P2F_RAY_FAILURE;
    }
    std::copy_n(rays.xy.begin(), 2 * n, xy);
    *visible = rays.visible;
    return P2F_OK;
}

p2f_status p2f_linearize(const p2f_tracker* t, const p2f_pose* p, double* xy, uint32_t* visible,
                         double* jacobian) {
    if (!t || !p || !xy || !visible || !jacobian || !finite_pose(state(*p))) return P2F_BAD_INPUT;
    const uint32_t n = t->rig.spot_count;
    const uint32_t all_spots = all_spots_mask(n);
    *visible = 0;
    std::fill_n(xy, 2 * n, nan_value);
    std::fill_n(jacobian, 8 * n, nan_value);
    Rays rays;
    if (!optics::evaluate(t->cornea, t->rig, state(*p), all_spots, nullptr, true, rays)) {
        return P2F_RAY_FAILURE;
    }
    std::copy_n(rays.xy.begin(), 2 * n, xy);
    for (uint32_t i = 0; i < 2 * n; ++i) std::copy_n(rays.jac[i], 4, jacobian + 4 * i);
    *visible = rays.visible;
    return P2F_OK;
}

p2f_status p2f_estimate(const p2f_tracker* t, const double* xy, uint32_t mask,
                        const p2f_pose* previous, double noise_nm, p2f_result* out) {
    if (!out) return P2F_BAD_INPUT;
    *out = {{nan_value, nan_value, nan_value, nan_value}, nan_value, nan_value, nan_value, 0, 0, 0, 0};
    if (!t || !xy) return P2F_BAD_INPUT;
    const uint32_t n = t->rig.spot_count;
    const uint32_t all_spots = all_spots_mask(n);
    if ((mask & ~all_spots) || !std::isfinite(noise_nm) || (noise_nm < 0. && noise_nm != -1.) ||
        (previous && !finite_pose(state(*previous)))) return P2F_BAD_INPUT;
    Spots obs{};
    std::copy_n(xy, 2 * n, obs.begin());
    unsigned count = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(obs[2 * i]) || !std::isfinite(obs[2 * i + 1])) mask &= ~(1u << i);
        if (mask & (1u << i)) ++count;
    }
    out->used_mask = mask;
    if (count < 2) return P2F_INSUFFICIENT_SPOTS;
    double grid_cost = std::numeric_limits<double>::infinity();
    const Entry* grid = nearest(*t, obs, mask, grid_cost);
    double best_cost = std::numeric_limits<double>::infinity();
    auto try_start = [&](const State& start, double initial_limit, bool from_previous) {
        Fit f;
        if (!refine(*t, obs, mask, start, initial_limit, f) ||
            (f.rays.visible & mask) != mask || f.cost >= best_cost) {
            return false;
        }
        double gaze = nan_value, shift = nan_value;
        const int rank = uncertainty(f.rays, n, mask, f.p[1], noise_nm, gaze, shift);
        if (rank < 4) return false;
        best_cost = f.cost;
        *out = {output_pose(f.p), std::sqrt(f.cost / (2 * count)), gaze, shift, uint32_t(rank),
                mask, f.iterations, uint32_t(from_previous)};
        // A physical, well-fitting solution needs no additional blind starts.
        const double tolerance = noise_nm >= 0. ? std::max(1e-5, .004 * noise_nm) : 1e-5;
        return out->residual_rms_um <= tolerance;
    };
    if (previous) {
        auto prior = state(*previous);
        for (int k = 0; k < 4; ++k) prior[k] = std::clamp(prior[k], -limit[k], limit[k]);
        if (try_start(prior, grid_cost + 1e-12, true)) return P2F_OK;
    }
    if (grid && try_start(grid->pose, std::numeric_limits<double>::infinity(), false)) return P2F_OK;
    if (grid) {
        double second_cost = std::numeric_limits<double>::infinity();
        const Entry* second = nearest(*t, obs, mask, second_cost, grid);
        if (second && try_start(second->pose, std::numeric_limits<double>::infinity(), false)) {
            return P2F_OK;
        }
        // Fallback starts across YDE slices and opposite ADE sign guard against
        // wrong-basin initialization when subsets of cameras are occluded.
        for (double y_slice : {-1., 0., 1.}) {
            double slice_cost = std::numeric_limits<double>::infinity();
            const Entry* cand = nearest_if(*t, obs, mask, slice_cost, [&](const Entry& e) {
                return e.pose[3] == y_slice && &e != grid && &e != second;
            });
            if (cand && try_start(cand->pose, std::numeric_limits<double>::infinity(), false)) {
                return P2F_OK;
            }
        }
        if (grid->pose[0] != 0.) {
            double opp_cost = std::numeric_limits<double>::infinity();
            const Entry* cand = nearest_if(*t, obs, mask, opp_cost, [&](const Entry& e) {
                return e.pose[0] * grid->pose[0] < 0.;
            });
            if (cand) try_start(cand->pose, std::numeric_limits<double>::infinity(), false);
        }
    }
    return std::isfinite(best_cost) ? P2F_OK : P2F_NO_POSE;
}
}
