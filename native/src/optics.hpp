#pragma once
#include "p2_finite.h"
#include <array>
#include <cstdint>

namespace optics {
constexpr double pi = 3.14159265358979323846;
constexpr double sensor_scale_mm = -5.704301867483577 - 5.83 + 3.2;
constexpr std::array<double, 4> pose_unit{1./60, 1./60, .001, .001};
using State = std::array<double, 4>;
using Spots = std::array<double, 16>;
// The original prescription contains the Y-meridian profiles and ADE depth.
struct Eye : p2f_cornea {
    double front_rx, front_kx, back_rx, back_kx, bde_depth;
    explicit Eye(const p2f_cornea& c) : p2f_cornea(c),
        front_rx(c.front_radius_mm), front_kx(c.front_conic),
        back_rx(c.back_radius_mm), back_kx(c.back_conic), bde_depth(c.pivot_depth_mm) {}
    explicit Eye(const p2f_biconic_cornea& c)
        : p2f_cornea{c.front_ry_mm, c.front_ky, c.thickness_mm, c.back_ry_mm,
                     c.back_ky, c.index, c.ade_depth_mm, c.clear_radius_mm},
          front_rx(c.front_rx_mm), front_kx(c.front_kx), back_rx(c.back_rx_mm),
          back_kx(c.back_kx), bde_depth(c.bde_depth_mm) {}
};
struct Rays {
    Spots xy{};
    double jac[16][4]{};  // sensor um / (arcmin, arcmin, um, um)
    uint32_t visible = 0;
};
// A hint supplies image-plane intersections (mm) as starting values for the
// physical chief-ray solve. Sensor positions are always recomputed.
bool evaluate(const Eye& c, const State& p, uint32_t requested, const Spots* hint,
              bool need_jacobian, Rays& out);
}
