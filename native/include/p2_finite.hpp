#pragma once
#include "p2_finite.h"
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace p2finite {
using Spots = std::array<double, 16>;

inline p2f_source make_source_xyz(double x_mm, double y_mm, double z_mm,
                                  double ade_deg = 0.0, double bde_deg = 0.0,
                                  double cde_deg = 0.0) {
    return {{x_mm, y_mm, z_mm}, ade_deg, bde_deg, cde_deg};
}

inline p2f_source make_source_polar_xz(double r_mm, double phi_deg, double bde_deg,
                                       double y_mm = 0.0, double ade_deg = 0.0,
                                       double cde_deg = 0.0) {
    constexpr double deg2rad = 3.14159265358979323846 / 180.0;
    const double phi = phi_deg * deg2rad;
    return {{r_mm * std::sin(phi), y_mm, -r_mm * std::cos(phi)}, ade_deg, bde_deg, cde_deg};
}

inline p2f_camera make_camera_xyz(double x_mm, double y_mm, double z_mm,
                                  double ade_deg, double bde_deg, double cde_deg,
                                  double sensor_scale_mm) {
    return {{x_mm, y_mm, z_mm}, ade_deg, bde_deg, cde_deg, sensor_scale_mm};
}

inline p2f_camera make_camera_polar_xz(double r_mm, double phi_deg, double bde_deg,
                                       double sensor_scale_mm, double y_mm = 0.0,
                                       double ade_deg = 0.0, double cde_deg = 0.0) {
    constexpr double deg2rad = 3.14159265358979323846 / 180.0;
    const double phi = phi_deg * deg2rad;
    return {{r_mm * std::sin(phi), y_mm, -r_mm * std::cos(phi)},
            ade_deg, bde_deg, cde_deg, sensor_scale_mm};
}

class Tracker {
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> handle_{nullptr, p2f_destroy};
public:
    explicit Tracker(const p2f_cornea& cornea) {
        p2f_tracker* handle = nullptr;
        const auto status = p2f_create(&cornea, &handle);
        if (status != P2F_OK) throw std::runtime_error(p2f_status_message(status));
        handle_.reset(handle);
    }
    Tracker(const p2f_cornea& cornea, const p2f_rig& rig) {
        p2f_tracker* handle = nullptr;
        const auto status = p2f_create_with_rig(&cornea, &rig, &handle);
        if (status != P2F_OK) throw std::runtime_error(p2f_status_message(status));
        handle_.reset(handle);
    }
    Tracker(const p2f_cornea& cornea, const p2f_source& source, const p2f_camera& camera) {
        const p2f_channel channels[2]{{source, camera, 0u}, {source, camera, 1u}};
        const p2f_rig rig{2u, channels};
        p2f_tracker* handle = nullptr;
        const auto status = p2f_create_with_rig(&cornea, &rig, &handle);
        if (status != P2F_OK) throw std::runtime_error(p2f_status_message(status));
        handle_.reset(handle);
    }
    explicit Tracker(const p2f_biconic_cornea& cornea) {
        p2f_tracker* handle = nullptr;
        const auto status = p2f_create_biconic(&cornea, &handle);
        if (status != P2F_OK) throw std::runtime_error(p2f_status_message(status));
        handle_.reset(handle);
    }
    Tracker(const p2f_biconic_cornea& cornea, const p2f_rig& rig) {
        p2f_tracker* handle = nullptr;
        const auto status = p2f_create_biconic_with_rig(&cornea, &rig, &handle);
        if (status != P2F_OK) throw std::runtime_error(p2f_status_message(status));
        handle_.reset(handle);
    }
    Tracker(const p2f_biconic_cornea& cornea, const p2f_source& source, const p2f_camera& camera) {
        const p2f_channel channels[2]{{source, camera, 0u}, {source, camera, 1u}};
        const p2f_rig rig{2u, channels};
        p2f_tracker* handle = nullptr;
        const auto status = p2f_create_biconic_with_rig(&cornea, &rig, &handle);
        if (status != P2F_OK) throw std::runtime_error(p2f_status_message(status));
        handle_.reset(handle);
    }
    uint32_t spot_count() const { return p2f_spot_count(handle_.get()); }

    p2f_status predict(const p2f_pose& p, double* xy, uint32_t& visible) const {
        return p2f_predict(handle_.get(), &p, xy, &visible);
    }
    p2f_status predict(const p2f_pose& p, std::vector<double>& xy, uint32_t& visible) const {
        xy.resize(static_cast<std::size_t>(2u) * spot_count());
        return p2f_predict(handle_.get(), &p, xy.data(), &visible);
    }
    p2f_status predict(const p2f_pose& p, Spots& xy, uint32_t& visible) const {
        if (spot_count() != 8u) return P2F_BAD_INPUT;
        return p2f_predict(handle_.get(), &p, xy.data(), &visible);
    }
    p2f_status linearize(const p2f_pose& p, double* xy, uint32_t& visible,
                         double* jacobian) const {
        return p2f_linearize(handle_.get(), &p, xy, &visible, jacobian);
    }
    p2f_status linearize(const p2f_pose& p, std::vector<double>& xy, uint32_t& visible,
                         std::vector<double>& jacobian) const {
        const auto n = static_cast<std::size_t>(spot_count());
        xy.resize(2u * n);
        jacobian.resize(8u * n);
        return p2f_linearize(handle_.get(), &p, xy.data(), &visible, jacobian.data());
    }
    p2f_status linearize(const p2f_pose& p, Spots& xy, uint32_t& visible,
                         std::array<double, 64>& jacobian) const {
        if (spot_count() != 8u) return P2F_BAD_INPUT;
        return p2f_linearize(handle_.get(), &p, xy.data(), &visible, jacobian.data());
    }
    p2f_status estimate(const double* xy, uint32_t mask, p2f_result& result,
                        double noise_nm = 75., const p2f_pose* previous = nullptr) const {
        return p2f_estimate(handle_.get(), xy, mask, previous, noise_nm, &result);
    }
    p2f_status estimate(const Spots& xy, uint32_t mask, p2f_result& result,
                        double noise_nm = 75., const p2f_pose* previous = nullptr) const {
        if (spot_count() != 8u) return P2F_BAD_INPUT;
        return p2f_estimate(handle_.get(), xy.data(), mask, previous, noise_nm, &result);
    }
};
}
