#pragma once

#include "uav/core/types.hpp"
#include "uav/telemetry/frame_observer.hpp"
#include "uav/telemetry/metrics_sink.hpp"
#include "uav/visualization/opencv_video_visualizer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace uav {

struct StreamEndpoint {
  std::string bind_address{"127.0.0.1"};
  std::uint16_t port{8080U};

  [[nodiscard]] bool operator==(const StreamEndpoint&) const noexcept = default;
};

struct MjpegStreamConfig {
  std::string bind_address{"127.0.0.1"};
  // Port 0 requests an OS-assigned ephemeral port (useful for automated tests).
  std::uint16_t port{8080U};
  int jpeg_quality{80};
  std::size_t max_clients{4U};
  OverlayOptions overlay{};
};

// Validates a dotted-quad IPv4 literal such as "127.0.0.1" or "0.0.0.0".
[[nodiscard]] bool is_valid_ipv4_address(std::string_view address) noexcept;

// Parses "<port>" (defaults to 127.0.0.1) or "<ipv4|localhost>:<port>".
// CLI ports must be in [1, 65535].
[[nodiscard]] StreamEndpoint parse_stream_endpoint(std::string_view spec);

// Extracts the request target from an HTTP/1.x GET request line, or nullopt
// if the method is not GET or the request line is malformed.
[[nodiscard]] std::optional<std::string> parse_http_request_target(
    std::string_view request);

[[nodiscard]] std::string format_mjpeg_http_response_header(
    std::string_view boundary = "uavframe");

[[nodiscard]] std::vector<std::uint8_t> format_mjpeg_frame_part(
    std::span<const std::uint8_t> jpeg_bytes,
    std::string_view boundary = "uavframe");

[[nodiscard]] std::string format_mjpeg_index_html_response();

// Lightweight HTTP MJPEG visualizer (GET /, GET /stream, GET /health).
// When zero clients are connected, on_frame skips overlay rendering and JPEG
// encoding to preserve headless performance.
class MjpegStreamVisualizer final : public IFrameObserver {
 public:
  explicit MjpegStreamVisualizer(MjpegStreamConfig config);
  ~MjpegStreamVisualizer() override;

  MjpegStreamVisualizer(const MjpegStreamVisualizer&) = delete;
  MjpegStreamVisualizer& operator=(const MjpegStreamVisualizer&) = delete;
  MjpegStreamVisualizer(MjpegStreamVisualizer&&) noexcept;
  MjpegStreamVisualizer& operator=(MjpegStreamVisualizer&&) noexcept;

  void on_frame(const Frame& frame,
                std::span<const Detection> detections,
                std::span<const Track> tracks,
                const FrameMetrics& metrics) override;

  void stop() noexcept;

  [[nodiscard]] const std::string& bind_address() const noexcept;
  [[nodiscard]] std::uint16_t bound_port() const noexcept;
  [[nodiscard]] std::size_t active_clients() const noexcept;
  [[nodiscard]] std::size_t frames_streamed() const noexcept;
  [[nodiscard]] std::size_t frames_skipped_idle() const noexcept;
  [[nodiscard]] static bool is_compiled_with_opencv() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_{};
};

}  // namespace uav
