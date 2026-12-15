#include "p2_finite.h"
#include "p2_finite.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <memory>

namespace {
constexpr double pi = 3.14159265358979323846;

bool near(double x, double expected, double tolerance) {
    return std::isfinite(x) && std::abs(x - expected) <= tolerance;
}

bool exercise(const p2f_cornea &cornea, const p2f_pose &truth) {
    p2f_tracker *raw = nullptr;
    if (p2f_create(&cornea, &raw) != P2F_OK) return false;
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> tracker(raw, p2f_destroy);
    if (p2f_spot_count(raw) != 8u) return false;
    std::array<double, 16> xy{}, linear_xy{};
    std::array<double, 64> jacobian{};
    uint32_t mask = 0, linear_mask = 0;
    if (p2f_predict(raw, &truth, xy.data(), &mask) != P2F_OK ||
        p2f_linearize(raw, &truth, linear_xy.data(), &linear_mask, jacobian.data()) != P2F_OK ||
        mask != linear_mask || mask == 0) return false;
    for (unsigned i = 0; i < xy.size(); ++i) {
        if ((mask & (1u << (i / 2))) && !near(linear_xy[i], xy[i], 1e-10)) return false;
    }
    p2f_result result{};
    if (p2f_estimate(raw, xy.data(), mask, nullptr, 75.0, &result) != P2F_OK ||
        result.used_mask != mask || result.rank != 4 || !(result.gaze_rms_arcmin > 0) ||
        !(result.translation_rms_um > 0) || !near(result.residual_rms_um, 0, 1e-5) ||
        !near(result.pose.ade_deg, truth.ade_deg, 1e-5) ||
        !near(result.pose.bde_deg, truth.bde_deg, 1e-5) ||
        !near(result.pose.xde_mm, truth.xde_mm, 1e-6) ||
        !near(result.pose.yde_mm, truth.yde_mm, 1e-6)) return false;
    const p2f_pose previous = result.pose;
    if (p2f_estimate(raw, xy.data(), mask, &previous, 75.0, &result) != P2F_OK) return false;
    const uint32_t one_spot = mask & (0u - mask);
    return p2f_estimate(raw, xy.data(), one_spot, nullptr, 75.0, &result) == P2F_INSUFFICIENT_SPOTS;
}

bool matches_codev_default_eight_zoom(const p2f_cornea &cornea) {
    // First continued off-grid validation pose of the 8-zoom (+-35 deg Y/X cross) lens, sensor mm.
    const p2f_pose truth{5.9719655, -15.5781939, 0.4271227, -0.7831998};
    const std::array<double, 16> reference{
        0.412275638907043, 0.568127026815332,
        0.362886143547577, 0.198206515630991,
        0.086781249931537, 0.450994606349873,
        0.477812330578577, 0.500761544104603,
        0.517032168946121, 0.378927396213396,
        0.436239977250638, 0.392296646482899,
        0.276931200437241, 0.477208730048494,
        0.320838156888348, 0.558676619507060};
    p2f_tracker *raw = nullptr;
    if (p2f_create(&cornea, &raw) != P2F_OK) return false;
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> tracker(raw, p2f_destroy);
    std::array<double, 16> xy{};
    std::array<double, 64> jac{};
    uint32_t mask = 0;
    if (p2f_linearize(raw, &truth, xy.data(), &mask, jac.data()) != P2F_OK || mask != 255u) {
        return false;
    }
    for (unsigned i = 0; i < reference.size(); ++i) {
        if (!near(xy[i], reference[i], 2e-8)) return false;
    }
    // Central difference of a one-thousandth arcminute perturbation in ADE and BDE.
    for (int axis = 0; axis < 2; ++axis) {
        auto plus = truth, minus = truth;
        if (axis == 0) { plus.ade_deg += .001 / 60.; minus.ade_deg -= .001 / 60.; }
        else { plus.bde_deg += .001 / 60.; minus.bde_deg -= .001 / 60.; }
        std::array<double, 16> hi{}, lo{};
        uint32_t hm = 0, lm = 0;
        if (p2f_predict(raw, &plus, hi.data(), &hm) != P2F_OK ||
            p2f_predict(raw, &minus, lo.data(), &lm) != P2F_OK) return false;
        for (unsigned j = 0; j < xy.size(); ++j) {
            if (!near(jac[4 * j + axis], (hi[j] - lo[j]) * 1000. / .002, 1e-6)) return false;
        }
    }
    return true;
}

bool independent_meridians_configured_rig() {
    // Configure the historical +-60 deg opposing-arm, 2-field rig purely via p2f_rig.
    const double s60 = std::sin(60.0 * pi / 180.0), c60 = std::cos(60.0 * pi / 180.0);
    const double scale60 = -5.704301867483577 - 5.83 + 3.2;
    p2f_channel channels[8]{};
    int idx = 0;
    for (uint32_t posterior = 0; posterior <= 1u; ++posterior) {
        for (double arm_sign : {-1.0, 1.0}) {
            const double arm_deg = 60.0 * arm_sign;
            const double s = s60 * arm_sign;
            for (double xob : {2.0, -2.0}) {
                channels[idx++] = {
                    {{xob, 17.0 * s, -17.0 * c60}, -arm_deg, 0.0, 0.0},
                    {{0.0, -17.0 * s, -17.0 * c60}, arm_deg, 0.0, 0.0, scale60},
                    posterior,
                };
            }
        }
    }
    const p2f_rig rig60{8u, channels};
    const p2f_biconic_cornea c{7.90, 7.66, -.20, -.10, 6.48, 6.32, -.32, -.23,
                               .55, 1.36873, 12.5, 15.3, 5.0};
    p2f_tracker *raw = nullptr;
    if (p2f_create_biconic_with_rig(&c, &rig60, &raw) != P2F_OK) return false;
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> tracker(raw, p2f_destroy);
    // Independent CODE V AAS reference for the +-60 deg 2-field rig.
    const p2f_pose reference_pose{10, 8, 0, 0};
    const std::array<double, 16> reference{
        -.485917080451212, .0987378507442135, -.0210357445581782, .0634719941683065,
        -.503739329390632, .232951719294364, -.0384608516712066, .265900231122834,
        -.537748895343755, .0317852167063806, -.143531041872526, .00117770054009947,
        -.569879794187942, .423667776831437, -.174912920043519, .449476601845015};
    std::array<double, 16> predicted{};
    uint32_t reference_mask = 0;
    if (p2f_predict(raw, &reference_pose, predicted.data(), &reference_mask) != P2F_OK ||
        reference_mask != 255u) return false;
    for (unsigned j = 0; j < reference.size(); ++j) {
        if (!near(predicted[j], reference[j], 2e-8)) return false;
    }
    const p2f_pose pose{10, 8, .15, -.30};
    std::array<double, 16> xy{};
    std::array<double, 64> jac{};
    uint32_t mask = 0;
    if (p2f_linearize(raw, &pose, xy.data(), &mask, jac.data()) != P2F_OK) return false;
    p2f_result result{};
    if (p2f_estimate(raw, xy.data(), mask, nullptr, 75., &result) != P2F_OK ||
        !near(result.pose.ade_deg, pose.ade_deg, 1e-5) ||
        !near(result.pose.bde_deg, pose.bde_deg, 1e-5) ||
        !near(result.pose.xde_mm, pose.xde_mm, 1e-6) ||
        !near(result.pose.yde_mm, pose.yde_mm, 1e-6)) return false;
    auto plus = pose, minus = pose;
    plus.bde_deg += .001 / 60.;
    minus.bde_deg -= .001 / 60.;
    std::array<double, 16> hi{}, lo{};
    uint32_t hi_mask = 0, lo_mask = 0;
    if (p2f_predict(raw, &plus, hi.data(), &hi_mask) != P2F_OK ||
        p2f_predict(raw, &minus, lo.data(), &lo_mask) != P2F_OK) return false;
    for (unsigned j = 0; j < xy.size(); ++j) {
        if (!near(jac[4 * j + 1], (hi[j] - lo[j]) * 1000. / .002, 1e-6)) return false;
    }
    return true;
}

bool custom_four_spot_rig(const p2f_cornea &cornea) {
    // Subset configuration: 4 spots (Y1/Y2 only) to verify dynamic spot_count support.
    p2f_channel full[8]{};
    p2f_rig full_rig{};
    p2f_default_rig(full, &full_rig);
    const p2f_channel subset[4]{full[0], full[1], full[4], full[5]};
    const p2f_rig rig4{4u, subset};
    p2f_tracker *raw = nullptr;
    if (p2f_create_with_rig(&cornea, &rig4, &raw) != P2F_OK) return false;
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> tracker(raw, p2f_destroy);
    if (p2f_spot_count(raw) != 4u) return false;
    const p2f_pose truth{-11.4583966, 5.5541031, -0.2186813, -0.9255673};
    std::array<double, 8> xy{};
    std::array<double, 32> jac{};
    uint32_t mask = 0;
    if (p2f_linearize(raw, &truth, xy.data(), &mask, jac.data()) != P2F_OK || mask != 0x0fu) {
        return false;
    }
    p2f_result result{};
    return p2f_estimate(raw, xy.data(), mask, nullptr, 75.0, &result) == P2F_OK &&
           result.rank == 4u && near(result.residual_rms_um, 0.0, 1e-5) &&
           near(result.pose.ade_deg, truth.ade_deg, 1e-5) &&
           near(result.pose.bde_deg, truth.bde_deg, 1e-5) &&
           near(result.pose.xde_mm, truth.xde_mm, 1e-6) &&
           near(result.pose.yde_mm, truth.yde_mm, 1e-6);
}
bool configured_single_source_camera_macro_rig() {
    // Configure PMMA 2-spot macro rig via explicit source position/angle and camera position/angle.
    const p2f_biconic_cornea pmma{7.82, 7.82, 0.0, 0.0, 4.14, 4.14, 0.0, 0.0,
                                  0.55, 1.484978, 14.58, 14.58, 4.10};
    const p2f_source src = p2finite::make_source_polar_xz(14.97, -21.24, -21.24);
    const p2f_camera cam = p2finite::make_camera_polar_xz(185.74, 31.46, 30.08, -154.35);
    p2finite::Tracker tracker(pmma, src, cam);
    if (tracker.spot_count() != 2u) return false;

    const p2f_pose truth{0.0, 10.0, 0.0, 0.0};
    std::vector<double> xy, jac, hi, lo;
    uint32_t mask = 0, hi_mask = 0, lo_mask = 0;
    if (tracker.linearize(truth, xy, mask, jac) != P2F_OK || mask != 0x03u ||
        xy.size() != 4u || jac.size() != 16u) {
        return false;
    }
    // Check central-difference BDE Jacobian against analytic dual derivative.
    auto plus = truth, minus = truth;
    plus.bde_deg += .001 / 60.;
    minus.bde_deg -= .001 / 60.;
    if (tracker.predict(plus, hi, hi_mask) != P2F_OK ||
        tracker.predict(minus, lo, lo_mask) != P2F_OK) {
        return false;
    }
    for (std::size_t j = 0; j < xy.size(); ++j) {
        if (!near(jac[4 * j + 1], (hi[j] - lo[j]) * 1000. / .002, 1e-4)) return false;
    }
    p2f_result result{};
    return tracker.estimate(xy.data(), mask, result, 75.0) == P2F_OK &&
           result.rank == 4u && near(result.residual_rms_um, 0.0, 1e-5) &&
           near(result.pose.ade_deg, truth.ade_deg, 1e-5) &&
           near(result.pose.bde_deg, truth.bde_deg, 1e-5) &&
           near(result.pose.xde_mm, truth.xde_mm, 1e-6) &&
           near(result.pose.yde_mm, truth.yde_mm, 1e-6);
}
}  // namespace

int main() {
    const p2f_cornea nominal{7.77, -0.15, 0.55, 6.4, -0.275, 1.36873, 13.8, 7.0};
    const p2f_cornea changed{8.0, -0.24, 0.58, 6.2, -0.35, 1.37, 13.2, 7.0};
    if (p2f_abi_version() != 2u ||
        !matches_codev_default_eight_zoom(nominal) ||
        !independent_meridians_configured_rig() ||
        !custom_four_spot_rig(nominal) ||
        !configured_single_source_camera_macro_rig() ||
        !exercise(nominal, {0.0, 0.0, 0.0, 0.0}) ||
        !exercise(changed, {7.2, -8.4, 0.24, -0.38})) {
        std::cerr << "Finite-eye prediction or pose-estimation contract failed.\n";
        return 1;
    }
}
