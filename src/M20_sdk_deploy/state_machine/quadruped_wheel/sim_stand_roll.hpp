// Optional flat-simulation input. The standing state remains the only command writer.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32.hpp>

namespace qw {
class SimStandRoll {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex_;
    Clock::time_point received_{};
    float target_ = 0.f, speed_ = 0.f;
    double last_step_ = 0.;
    bool ready_ = false;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr subscription_;

public:
    explicit SimStandRoll(const rclcpp::Node::SharedPtr& node) {
        subscription_ = node->create_subscription<std_msgs::msg::Float32>(
            "~/stand_roll_speed", 1, [this](std_msgs::msg::Float32::ConstSharedPtr msg) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!ready_) return;
                // Forward wheel speed in rad/s, expressed as positive for the caller.
                target_ = std::isfinite(msg->data) ? std::clamp(msg->data, 0.f, 2.f) : 0.f;
                received_ = Clock::now();
            });
    }

    void Reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        ready_ = false;
        target_ = speed_ = 0.f;
        received_ = {};
        last_step_ = 0.;
    }

    float JointVelocity(double telemetry_time) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!ready_) {
            ready_ = true;
            last_step_ = telemetry_time;
        }
        if (Clock::now() - received_ > std::chrono::milliseconds(250)) target_ = 0.f;
        const double dt = std::clamp(telemetry_time - last_step_, 0., 0.05);
        last_step_ = telemetry_time;
        const float max_change = static_cast<float>(2. * dt);  // rad/s per second
        speed_ += std::clamp(target_ - speed_, -max_change, max_change);
        return -speed_;  // All four wheel axes in M20.xml point toward body -Y.
    }
};
}
