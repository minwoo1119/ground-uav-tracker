#pragma once

#include "uav/telemetry/frame_observer.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace uav {

// Forwards each observed frame to multiple IFrameObserver instances in
// registration order without changing TrackingPipeline's single-observer port.
class CompositeFrameObserver final : public IFrameObserver {
 public:
  void add(IFrameObserver* observer) {
    if (observer != nullptr) {
      observers_.push_back(observer);
    }
  }

  void on_frame(const Frame& frame,
                std::span<const Detection> detections,
                std::span<const Track> tracks,
                const FrameMetrics& metrics) override {
    for (auto* observer : observers_) {
      observer->on_frame(frame, detections, tracks, metrics);
    }
  }

  [[nodiscard]] bool empty() const noexcept { return observers_.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return observers_.size(); }

 private:
  std::vector<IFrameObserver*> observers_{};
};

}  // namespace uav
