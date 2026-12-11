#pragma once
#include "p2_finite.h"
#include <array>
#include <memory>
#include <stdexcept>
#include <vector>

namespace p2finite {
using Spots = std::array<double, 16>;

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
    uint32_t spot_count() const { return p2f_spot_count(handle_.get()); }

    p2f_status predict(const p2f_pose& p, double* xy, uint32_t& visible) const {
        return p2f_predict(handle_.get(), &p, xy, &visible);
    }
    p2f_status predict(const p2f_pose& p, Spots& xy, uint32_t& visible) const {
        if (spot_count() != 8u) return P2F_BAD_INPUT;
        return p2f_predict(handle_.get(), &p, xy.data(), &visible);
    }
    p2f_status linearize(const p2f_pose& p, double* xy, uint32_t& visible,
                         double* jacobian) const {
        return p2f_linearize(handle_.get(), &p, xy, &visible, jacobian);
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
