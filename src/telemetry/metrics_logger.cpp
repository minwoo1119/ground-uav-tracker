#include "uav/telemetry/metrics_logger.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace uav {
namespace {

[[nodiscard]] std::string lowercase_ascii(std::string_view input) {
  std::string result;
  result.reserve(input.size());
  for (const char ch : input) {
    result.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(ch))));
  }
  return result;
}

[[nodiscard]] std::filesystem::path normalize_for_comparison(
    const std::filesystem::path& path) {
  std::error_code error;
  auto canonical = std::filesystem::weakly_canonical(path, error);
  if (!error) {
    return canonical.lexically_normal();
  }
  return path.lexically_normal();
}

[[nodiscard]] bool paths_refer_to_same_target(
    const std::filesystem::path& lhs,
    const std::filesystem::path& rhs) {
  std::error_code error;
  if (std::filesystem::equivalent(lhs, rhs, error) && !error) {
    return true;
  }
  const auto lhs_norm = normalize_for_comparison(lhs);
  const auto rhs_norm = normalize_for_comparison(rhs);
#ifdef _WIN32
  return lowercase_ascii(lhs_norm.string()) ==
         lowercase_ascii(rhs_norm.string());
#else
  return lhs_norm == rhs_norm;
#endif
}

[[nodiscard]] std::int64_t nearest_rank_percentile(
    const std::vector<std::int64_t>& sorted,
    double percentile) noexcept {
  const double rank =
      std::ceil((percentile / 100.0) * static_cast<double>(sorted.size()));
  const auto one_based = static_cast<std::size_t>(std::max(1.0, rank));
  const std::size_t index = std::min(sorted.size() - 1U, one_based - 1U);
  return sorted[index];
}

}  // namespace

LatencyStats compute_latency_stats(std::span<const std::int64_t> samples_us) {
  if (samples_us.empty()) {
    return {};
  }
  std::vector<std::int64_t> sorted(samples_us.begin(), samples_us.end());
  std::sort(sorted.begin(), sorted.end());

  double sum = 0.0;
  for (const auto sample : sorted) {
    sum += static_cast<double>(sample);
  }
  return LatencyStats{
      .min_us = sorted.front(),
      .mean_us = sum / static_cast<double>(sorted.size()),
      .p50_us = nearest_rank_percentile(sorted, 50.0),
      .p95_us = nearest_rank_percentile(sorted, 95.0),
      .p99_us = nearest_rank_percentile(sorted, 99.0),
      .max_us = sorted.back(),
  };
}

void validate_metrics_output_path(
    const std::filesystem::path& output_path,
    std::span<const std::filesystem::path> protected_paths) {
  if (output_path.empty()) {
    throw std::invalid_argument("metrics output path must not be empty");
  }
  const std::string ext = lowercase_ascii(output_path.extension().string());
  if (ext != ".csv") {
    throw std::invalid_argument(
        "unsupported metrics output extension (supported: .csv): " +
        output_path.string());
  }

  const auto parent = output_path.parent_path();
  if (!parent.empty()) {
    std::error_code error;
    if (!std::filesystem::exists(parent, error) || error ||
        !std::filesystem::is_directory(parent, error) || error) {
      throw std::invalid_argument(
          "metrics output parent directory does not exist: " +
          parent.string());
    }
  }

  if (std::filesystem::exists(output_path)) {
    throw std::invalid_argument("metrics output already exists: " +
                                output_path.string());
  }

  for (const auto& protected_path : protected_paths) {
    if (protected_path.empty()) {
      continue;
    }
    if (paths_refer_to_same_target(output_path, protected_path)) {
      throw std::invalid_argument(
          "metrics output path collides with another input or output: " +
          protected_path.string());
    }
  }
}

MetricsAggregator::MetricsAggregator(IMetricsSink* downstream) noexcept
    : downstream_(downstream) {}

void MetricsAggregator::write(const FrameMetrics& metrics) {
  if (downstream_ != nullptr) {
    downstream_->write(metrics);
  }
  total_detections_ += metrics.detection_count;
  total_tracks_ += metrics.track_count;
  total_processing_us_ += metrics.processing_time.count();
  total_detection_us_ += metrics.detection_time.count();
  total_tracking_us_ += metrics.tracking_time.count();
  processing_us_.push_back(metrics.processing_time.count());
  detection_us_.push_back(metrics.detection_time.count());
  tracking_us_.push_back(metrics.tracking_time.count());
}

MetricsSummary MetricsAggregator::summarize() const {
  return MetricsSummary{
      .frame_count = processing_us_.size(),
      .total_detections = total_detections_,
      .total_tracks = total_tracks_,
      .total_processing_us = total_processing_us_,
      .total_detection_us = total_detection_us_,
      .total_tracking_us = total_tracking_us_,
      .processing = compute_latency_stats(processing_us_),
      .detection = compute_latency_stats(detection_us_),
      .tracking = compute_latency_stats(tracking_us_),
  };
}

CsvMetricsWriter::CsvMetricsWriter(const std::filesystem::path& output_path)
    : output_path_(output_path) {
  validate_metrics_output_path(output_path_);
  stream_.open(output_path_, std::ios::out);
  if (!stream_.is_open()) {
    throw std::runtime_error("failed to open metrics output: " +
                             output_path_.string());
  }
  stream_.imbue(std::locale::classic());
  stream_ << "frame_id,captured_at_us,detection_count,track_count,"
             "detection_us,tracking_us,processing_us\n";
  stream_.flush();
  if (!stream_) {
    throw std::runtime_error("failed to write metrics header: " +
                             output_path_.string());
  }
}

void CsvMetricsWriter::write(const FrameMetrics& metrics) {
  if (metrics.frame_id == 0U) {
    throw std::invalid_argument("metrics output requires frame ID >= 1");
  }
  if (metrics.detection_time.count() < 0 || metrics.tracking_time.count() < 0 ||
      metrics.processing_time.count() < 0) {
    throw std::invalid_argument(
        "metrics output requires non-negative duration values");
  }

  std::ostringstream row;
  row.imbue(std::locale::classic());
  row << metrics.frame_id << ',' << metrics.captured_at.count() << ','
      << metrics.detection_count << ',' << metrics.track_count << ','
      << metrics.detection_time.count() << ',' << metrics.tracking_time.count()
      << ',' << metrics.processing_time.count() << '\n';

  stream_ << row.str();
  stream_.flush();
  if (!stream_) {
    throw std::runtime_error("failed to write metrics row: " +
                             output_path_.string());
  }
  ++rows_written_;
}

}  // namespace uav
