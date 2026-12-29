#include "uav/core/cli.hpp"
#include "uav/core/pipeline.hpp"
#include "uav/core/runtime_config.hpp"
#include "uav/detection/mot_replay_detector.hpp"
#include "uav/detection/onnx_yolox_detector.hpp"
#include "uav/telemetry/composite_frame_observer.hpp"
#include "uav/telemetry/metrics_logger.hpp"
#include "uav/telemetry/mot_track_writer.hpp"
#include "uav/tracking/kalman_iou_tracker.hpp"
#include "uav/video/mot_sequence_source.hpp"
#include "uav/video/opencv_frame_source.hpp"
#include "uav/visualization/mjpeg_stream_visualizer.hpp"
#include "uav/visualization/opencv_video_visualizer.hpp"
#include "uav/visualization/overlay.hpp"

#include <array>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#ifndef UAV_PROJECT_VERSION
#define UAV_PROJECT_VERSION "unknown"
#endif

namespace {

class SingleFrameSource final : public uav::IFrameSource {
 public:
  std::optional<uav::Frame> next() override {
    if (done_) {
      return std::nullopt;
    }
    done_ = true;
    return uav::Frame{
        .id = 1,
        .captured_at = uav::Timestamp{0},
        .image_size = {.width = 2, .height = 2},
    };
  }

 private:
  bool done_{};
};

class EmptyDetector final : public uav::IDetector {
 public:
  std::vector<uav::Detection> detect(const uav::Frame&) override {
    return {};
  }
};

class EmptyTracker final : public uav::ITracker {
 public:
  std::vector<uav::Track> update(
      const uav::Frame&,
      std::span<const uav::Detection>) override {
    return {};
  }
};

void print_latency_summary(const uav::MetricsSummary& summary) {
  std::cout << "  total_processing_us: " << summary.total_processing_us << '\n';
  if (summary.frame_count > 0U) {
    std::cout << "  processing_us (p50/p95/max): "
              << summary.processing.p50_us << " / " << summary.processing.p95_us
              << " / " << summary.processing.max_us << '\n'
              << "  detection_us  (p50/p95/max): "
              << summary.detection.p50_us << " / " << summary.detection.p95_us
              << " / " << summary.detection.max_us << '\n'
              << "  tracking_us   (p50/p95/max): "
              << summary.tracking.p50_us << " / " << summary.tracking.p95_us
              << " / " << summary.tracking.max_us << '\n';
  }
}

int run_self_check() {
  SingleFrameSource source;
  EmptyDetector detector;
  EmptyTracker tracker;
  uav::MetricsAggregator metrics_sink;
  uav::TrackingPipeline pipeline{source, detector, tracker, metrics_sink};
  const auto summary = pipeline.run();
  const bool ok = summary.frames_processed == 1U &&
                  summary.detections_produced == 0U &&
                  summary.tracks_produced == 0U &&
                  metrics_sink.count() == 1U;
  std::cout << (ok ? "self-check: OK" : "self-check: FAILED") << '\n'
            << "No detector model or tracker implementation was used.\n";
  return ok ? 0 : 1;
}

int run_mot_replay(
    const std::filesystem::path& sequence_dir,
    const std::optional<std::filesystem::path>& output_tracks_path,
    const std::optional<std::filesystem::path>& output_metrics_path) {
  if (output_tracks_path.has_value()) {
    uav::validate_mot_track_output_path(*output_tracks_path, sequence_dir);
  }
  if (output_metrics_path.has_value()) {
    std::vector<std::filesystem::path> protected_paths{
        sequence_dir / "seqinfo.ini",
        sequence_dir / "gt" / "gt.txt",
    };
    if (output_tracks_path.has_value()) {
      protected_paths.push_back(*output_tracks_path);
    }
    uav::validate_metrics_output_path(*output_metrics_path, protected_paths);
  }

  uav::MotSequenceFrameSource source{sequence_dir};
  uav::MotReplayDetector detector{sequence_dir};
  uav::KalmanIoUTracker tracker{};
  std::optional<uav::CsvMetricsWriter> metrics_writer;
  if (output_metrics_path.has_value()) {
    metrics_writer.emplace(*output_metrics_path);
  }
  uav::MetricsAggregator metrics_sink{
      metrics_writer.has_value() ? &metrics_writer.value() : nullptr};
  std::optional<uav::MotTrackWriter> track_writer;
  if (output_tracks_path.has_value()) {
    track_writer.emplace(*output_tracks_path);
  }

  uav::TrackingPipeline pipeline{
      source,
      detector,
      tracker,
      metrics_sink,
      track_writer.has_value() ? &track_writer.value() : nullptr,
  };
  const auto summary = pipeline.run();
  const auto metrics_summary = metrics_sink.summarize();

  std::cout << "mot-replay: " << source.info().name << '\n'
            << "  frames_processed:    " << summary.frames_processed << '\n'
            << "  detections_produced: " << summary.detections_produced << '\n'
            << "  tracks_produced:     " << summary.tracks_produced << '\n';
  print_latency_summary(metrics_summary);
  if (track_writer.has_value()) {
    std::cout << "  tracks_output:       "
              << track_writer->output_path().string() << '\n';
  }
  if (metrics_writer.has_value()) {
    std::cout << "  metrics_output:      "
              << metrics_writer->output_path().string() << '\n';
  }
  return 0;
}

int run_video_inference(
    const std::filesystem::path& config_path,
    const std::filesystem::path& input_path,
    const std::optional<std::filesystem::path>& output_tracks_path,
    const std::optional<std::filesystem::path>& output_video_path,
    const std::optional<std::filesystem::path>& output_metrics_path,
    const std::optional<std::string>& stream_mjpeg_endpoint) {
  const auto config = uav::load_runtime_config(config_path);
  std::optional<uav::StreamEndpoint> parsed_stream_endpoint;
  if (stream_mjpeg_endpoint.has_value()) {
    parsed_stream_endpoint = uav::parse_stream_endpoint(*stream_mjpeg_endpoint);
  }
  if (output_video_path.has_value()) {
    uav::validate_video_output_path(*output_video_path, input_path,
                                    output_tracks_path);
  }
  if (output_metrics_path.has_value()) {
    std::vector<std::filesystem::path> protected_paths{input_path};
    if (output_tracks_path.has_value()) {
      protected_paths.push_back(*output_tracks_path);
    }
    if (output_video_path.has_value()) {
      protected_paths.push_back(*output_video_path);
    }
    uav::validate_metrics_output_path(*output_metrics_path, protected_paths);
  }
  if (!uav::OpenCvFrameSource::is_compiled_with_opencv()) {
    throw std::runtime_error(
        "video inference requires an OpenCV-enabled build "
        "(UAV_ENABLE_OPENCV=ON)");
  }
  if (!uav::OnnxYoloXDetector::is_compiled_with_onnxruntime()) {
    throw std::runtime_error(
        "video inference requires an ONNX Runtime-enabled build "
        "(UAV_ENABLE_ONNXRUNTIME=ON)");
  }

  uav::OpenCvFrameSource source{input_path};
  uav::OnnxYoloXDetector detector{config.detector};
  uav::KalmanIoUTracker tracker{config.tracker};
  std::optional<uav::CsvMetricsWriter> metrics_writer;
  if (output_metrics_path.has_value()) {
    metrics_writer.emplace(*output_metrics_path);
  }
  uav::MetricsAggregator metrics_sink{
      metrics_writer.has_value() ? &metrics_writer.value() : nullptr};
  std::optional<uav::MotTrackWriter> track_writer;
  if (output_tracks_path.has_value()) {
    track_writer.emplace(*output_tracks_path);
  }
  std::optional<uav::OpenCvVideoVisualizer> video_visualizer;
  if (output_video_path.has_value()) {
    video_visualizer.emplace(uav::VideoVisualizerConfig{
        .output_path = *output_video_path,
        .frame_size = source.image_size(),
        .fps = source.fps(),
    });
  }
  std::optional<uav::MjpegStreamVisualizer> mjpeg_visualizer;
  if (parsed_stream_endpoint.has_value()) {
    mjpeg_visualizer.emplace(uav::MjpegStreamConfig{
        .bind_address = parsed_stream_endpoint->bind_address,
        .port = parsed_stream_endpoint->port,
    });
    std::cout << "mjpeg-stream: listening on http://"
              << mjpeg_visualizer->bind_address() << ':'
              << mjpeg_visualizer->bound_port()
              << "/ (stream: /stream)\n"
              << std::flush;
  }

  uav::CompositeFrameObserver composite_observer;
  if (video_visualizer.has_value()) {
    composite_observer.add(&video_visualizer.value());
  }
  if (mjpeg_visualizer.has_value()) {
    composite_observer.add(&mjpeg_visualizer.value());
  }

  uav::TrackingPipeline pipeline{
      source,
      detector,
      tracker,
      metrics_sink,
      track_writer.has_value() ? &track_writer.value() : nullptr,
      composite_observer.empty() ? nullptr : &composite_observer,
  };
  const auto summary =
      pipeline.run(uav::RunOptions{.max_frames = config.max_frames});
  if (video_visualizer.has_value()) {
    video_visualizer->close();
  }
  if (mjpeg_visualizer.has_value()) {
    mjpeg_visualizer->stop();
  }
  const auto metrics_summary = metrics_sink.summarize();

  std::cout << "video-inference: " << input_path.string() << '\n'
            << "  frames_processed:    " << summary.frames_processed << '\n'
            << "  detections_produced: " << summary.detections_produced << '\n'
            << "  tracks_produced:     " << summary.tracks_produced << '\n';
  print_latency_summary(metrics_summary);
  if (track_writer.has_value()) {
    std::cout << "  tracks_output:       "
              << track_writer->output_path().string() << '\n';
  }
  if (video_visualizer.has_value()) {
    std::cout << "  video_output:        "
              << video_visualizer->output_path().string() << '\n';
  }
  if (metrics_writer.has_value()) {
    std::cout << "  metrics_output:      "
              << metrics_writer->output_path().string() << '\n';
  }
  if (mjpeg_visualizer.has_value()) {
    std::cout << "  mjpeg_streamed:      "
              << mjpeg_visualizer->frames_streamed() << '\n'
              << "  mjpeg_skipped_idle:  "
              << mjpeg_visualizer->frames_skipped_idle() << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    std::vector<std::string_view> arguments;
    arguments.reserve(static_cast<std::size_t>(argc > 0 ? argc - 1 : 0));
    for (int index = 1; index < argc; ++index) {
      arguments.emplace_back(argv[index]);
    }

    const auto options = uav::parse_cli(arguments);
    switch (options.action) {
      case uav::CliAction::show_help:
        std::cout << uav::cli_usage();
        return 0;
      case uav::CliAction::show_version:
        std::cout << "uav-tracker " << UAV_PROJECT_VERSION << '\n';
        return 0;
      case uav::CliAction::self_check:
        return run_self_check();
      case uav::CliAction::replay_mot:
        return run_mot_replay(
            *options.replay_mot_dir,
            options.output_tracks_path.has_value()
                ? std::optional<std::filesystem::path>{
                      *options.output_tracks_path}
                : std::nullopt,
            options.output_metrics_path.has_value()
                ? std::optional<std::filesystem::path>{
                      *options.output_metrics_path}
                : std::nullopt);
      case uav::CliAction::run:
        break;
    }

    return run_video_inference(
        *options.config_path,
        *options.input_source,
        options.output_tracks_path.has_value()
            ? std::optional<std::filesystem::path>{
                  *options.output_tracks_path}
            : std::nullopt,
        options.output_video_path.has_value()
            ? std::optional<std::filesystem::path>{
                  *options.output_video_path}
            : std::nullopt,
        options.output_metrics_path.has_value()
            ? std::optional<std::filesystem::path>{
                  *options.output_metrics_path}
            : std::nullopt,
        options.stream_mjpeg_endpoint);
  } catch (const std::invalid_argument& error) {
    std::cerr << "error: " << error.what() << "\n\n" << uav::cli_usage();
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 3;
  }
}
