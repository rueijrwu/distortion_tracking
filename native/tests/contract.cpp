#include "p2_finite.h"

#include <array>
#include <cmath>
#include <iostream>
#include <memory>

namespace {
bool near(double x, double expected, double tolerance) {
    return std::isfinite(x) && std::abs(x - expected) <= tolerance;
}

bool exercise(const p2f_cornea &cornea, const p2f_pose &truth) {
    p2f_tracker *raw = nullptr;
    if (p2f_create(&cornea, &raw) != P2F_OK) return false;
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> tracker(raw, p2f_destroy);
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

bool matches_codev(const p2f_cornea &cornea) {
    // First continued off-grid validation pose, sensor millimetres.
    const p2f_pose truth{5.9719655, -15.5781939, 0.4271227, -0.7831998};
    const double reference[]{0.057878269959, 0.115799979750, 0.515805622232, 0.156022402106,
                             0.091358226869, 0.439585757468, 0.550219836888, 0.402395651524};
    p2f_tracker *raw = nullptr;
    if (p2f_create(&cornea, &raw) != P2F_OK) return false;
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> tracker(raw, p2f_destroy);
    std::array<double, 16> xy{};
    uint32_t mask = 0;
    if (p2f_predict(raw, &truth, xy.data(), &mask) != P2F_OK || mask != 255) return false;
    for (unsigned i = 0; i < sizeof(reference) / sizeof(*reference); ++i) {
        if (!near(xy[i], reference[i], 2e-8)) return false;
    }
    return true;
}

bool independent_meridians() {
    const p2f_biconic_cornea c{7.90,7.66,-.20,-.10,6.48,6.32,-.32,-.23,.55,1.36873,12.5,15.3,5.};
    p2f_tracker *raw = nullptr;
    if (p2f_create_biconic(&c,&raw) != P2F_OK) return false;
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> tracker(raw,p2f_destroy);
    // Independent CODE V AAS reference. Both axial pivots are active, and
    // the measured XDE/YDE are zero. Each pair is (sensor X, sensor Y) in mm.
    const p2f_pose reference_pose{10,8,0,0};
    const std::array<double,16> reference{
        -.485917080451212,.0987378507442135, -.0210357445581782,.0634719941683065,
        -.503739329390632,.232951719294364, -.0384608516712066,.265900231122834,
        -.537748895343755,.0317852167063806, -.143531041872526,.00117770054009947,
        -.569879794187942,.423667776831437, -.174912920043519,.449476601845015};
    std::array<double,16> predicted{};
    uint32_t reference_mask = 0;
    if (p2f_predict(raw,&reference_pose,predicted.data(),&reference_mask) != P2F_OK ||
        reference_mask != 255) return false;
    for (unsigned j=0; j<reference.size(); ++j) {
        if (!near(predicted[j],reference[j],2e-8)) return false;
    }
    const p2f_pose pose{10,8,.15,-.30};
    std::array<double,16> xy{};
    std::array<double,64> jac{};
    uint32_t mask = 0;
    if (p2f_linearize(raw,&pose,xy.data(),&mask,jac.data()) != P2F_OK) return false;
    p2f_result result{};
    if (p2f_estimate(raw,xy.data(),mask,nullptr,75.,&result) != P2F_OK ||
        !near(result.pose.ade_deg,pose.ade_deg,1e-5) ||
        !near(result.pose.bde_deg,pose.bde_deg,1e-5) ||
        !near(result.pose.xde_mm,pose.xde_mm,1e-6) ||
        !near(result.pose.yde_mm,pose.yde_mm,1e-6)) return false;
    // Central difference of a one-thousandth arcminute perturbation in BDE.
    auto plus=pose, minus=pose;
    plus.bde_deg += .001/60;
    minus.bde_deg -= .001/60;
    std::array<double,16> hi{}, lo{};
    uint32_t hi_mask = 0, lo_mask = 0;
    if (p2f_predict(raw,&plus,hi.data(),&hi_mask) != P2F_OK ||
        p2f_predict(raw,&minus,lo.data(),&lo_mask) != P2F_OK) return false;
    for (unsigned j=0; j<xy.size(); ++j) {
        if (!near(jac[4*j+1],(hi[j]-lo[j])*1000/.002,1e-6)) return false;
    }
    return true;
}
}

int main() {
    const p2f_cornea nominal{7.77, -0.15, 0.55, 6.4, -0.275, 1.36873, 13.8, 5.0};
    const p2f_cornea changed{8.0, -0.24, 0.58, 6.2, -0.35, 1.37, 13.2, 5.0};
    if (p2f_abi_version() != 1 || !matches_codev(nominal) || !independent_meridians() ||
        !exercise(nominal, {0.0, 0.0, 0.0, 0.0}) ||
        !exercise(changed, {7.2, -8.4, 0.24, -0.38})) {
        std::cerr << "Finite-eye prediction or pose-estimation contract failed.\n";
        return 1;
    }
}
