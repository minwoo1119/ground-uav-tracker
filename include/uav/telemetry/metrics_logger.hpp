#pragma once

#include "uav/telemetry/metrics_sink.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

namespace uav {

struct LatencyStats {
  std::int64_t min_us{};
  double mean_us{};
  std::int64_t p50_us{};
  std::int64_t p95_us{};
  std::int64_t p99_us{};
  std::int64_t max_us{};
};

struct MetricsSummary {
  std::size_t frame_count{};
  std::size_t total_detections{};
  std::size_t total_tracks{};
  std::int64_t total_processing_us{};
  std::int64_t total_detection_us{};
  std::int64_t total_tracking_us{};
  LatencyStats processing{};
  LatencyStats detection{};
  LatencyStats tracking{};
};

// Computes min, mean, max, and nearest-rank percentiles (p50, p95, p99).
// Returns zero-initialized stats when samples_us is empty.
[[nodiscard]] LatencyStats compute_latency_stats(
    std::span<const std::int64_t> samples_us);

void validate_metrics_output_path(
    const std::filesystem::path& output_path,
    std::span<const std::filesystem::path> protected_paths = {});

class MetricsAggregator final : public IMetricsSink {
 public:
  explicit MetricsAggregator(IMetricsSink* downstream = nullptr) noexcept;

  void write(const FrameMetrics& metrics) override;

  [[nodiscard]] MetricsSummary summarize() const;
  [[nodiscard]] std::size_t count() const noexcept {
    return processing_us_.size();
  }

 private:
  IMetricsSink* downstream_{};
  std::size_t total_detections_{};
  std::size_t total_tracks_{};
  std::int64_t total_processing_us_{};
  std::int64_t total_detection_us_{};
  std::int64_t total_tracking_us_{};
  std::vector<std::int64_t> processing_us_{};
  std::vector<std::int64_t> detection_us_{};
  std::vector<std::int64_t> tracking_us_{};
};

class CsvMetricsWriter final : public IMetricsSink {
 public:
  explicit CsvMetricsWriter(const std::filesystem::path& output_path);

  void write(const FrameMetrics& metrics) override;

  [[nodiscard]] const std::filesystem::path& output_path() const noexcept {
    return output_path_;
  }
  [[nodiscard]] std::size_t rows_written() const noexcept {
    return rows_written_;
  }

 private:
  std::filesystem::path output_path_;
  std::ofstream stream_;
  std::size_t rows_written_{};
};

}  // namespace uav
