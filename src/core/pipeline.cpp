#include "uav/core/pipeline.hpp"

#include <chrono>
#include <stdexcept>

namespace uav {

TrackingPipeline::TrackingPipeline(IFrameSource& source,
                                   IDetector& detector,
                                   ITracker& tracker,
                                   IMetricsSink& metrics_sink,
                                   ITrackSink* track_sink,
                                   IFrameObserver* observer) noexcept
    : source_(source),
      detector_(detector),
      tracker_(tracker),
      metrics_sink_(metrics_sink),
      track_sink_(track_sink),
      observer_(observer) {}

RunSummary TrackingPipeline::run(const RunOptions& options) {
  RunSummary summary{};
  while (options.max_frames == 0U ||
         summary.frames_processed < options.max_frames) {
    auto frame = source_.next();
    if (!frame.has_value()) {
      break;
    }
    if (!frame->is_valid()) {
      throw std::invalid_argument("frame source returned invalid image metadata");
    }
    if (last_timestamp_.has_value() &&
        frame->captured_at < last_timestamp_.value()) {
      throw std::invalid_argument(
          "frame source returned a timestamp older than the previous frame");
    }

    const auto started_at = std::chrono::steady_clock::now();
    auto detections = detector_.detect(*frame);
    const auto after_detect = std::chrono::steady_clock::now();
    auto tracks = tracker_.update(*frame, detections);
    const auto finished_at = std::chrono::steady_clock::now();

    const auto detection_elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(after_detect -
                                                              started_at);
    const auto tracking_elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(finished_at -
                                                              after_detect);
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
        finished_at - started_at);

    summary.detections_produced += detections.size();
    summary.tracks_produced += tracks.size();
    ++summary.frames_processed;
    last_timestamp_ = frame->captured_at;
    const FrameMetrics metrics{
        .frame_id = frame->id,
        .captured_at = frame->captured_at,
        .detection_count = detections.size(),
        .track_count = tracks.size(),
        .processing_time = elapsed,
        .detection_time = detection_elapsed,
        .tracking_time = tracking_elapsed,
    };
    if (track_sink_ != nullptr) {
      track_sink_->write(*frame, tracks);
    }
    metrics_sink_.write(metrics);
    if (observer_ != nullptr) {
      observer_->on_frame(*frame, detections, tracks, metrics);
    }
  }
  return summary;
}

}  // namespace uav
