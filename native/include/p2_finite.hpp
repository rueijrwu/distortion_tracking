#pragma once
#include "p2_finite.h"
#include <array>
#include <memory>
#include <stdexcept>

namespace p2finite {
using Spots = std::array<double, 16>;
class Tracker {
    std::unique_ptr<p2f_tracker, decltype(&p2f_destroy)> handle_{nullptr, p2f_destroy};
public:
    explicit Tracker(const p2f_cornea& cornea) {
        p2f_tracker* handle = nullptr;
        auto status = p2f_create(&cornea, &handle);
        if (status != P2F_OK) throw std::runtime_error(p2f_status_message(status));
        handle_.reset(handle);
    }
    explicit Tracker(const p2f_biconic_cornea& cornea) {
        p2f_tracker* handle = nullptr;
        const auto status = p2f_create_biconic(&cornea, &handle);
        if (status != P2F_OK) throw std::runtime_error(p2f_status_message(status));
        handle_.reset(handle);
    }
    p2f_status predict(const p2f_pose& p, Spots& xy, uint32_t& visible) const {
        return p2f_predict(handle_.get(), &p, xy.data(), &visible);
    }
    p2f_status linearize(const p2f_pose& p, Spots& xy, uint32_t& visible,
                         std::array<double, 64>& jacobian) const {
        return p2f_linearize(handle_.get(), &p, xy.data(), &visible, jacobian.data());
    }
    p2f_status estimate(const Spots& xy, uint32_t mask, p2f_result& result,
                        double noise_nm = 75., const p2f_pose* previous = nullptr) const {
        return p2f_estimate(handle_.get(), xy.data(), mask, previous, noise_nm, &result);
    }
};
}
