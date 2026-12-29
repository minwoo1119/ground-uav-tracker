#include "uav/visualization/mjpeg_stream_visualizer.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(UAV_HAS_OPENCV) && UAV_HAS_OPENCV
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif
#endif

namespace uav {
namespace {

constexpr std::string_view kMjpegBoundary = "uavframe";

[[nodiscard]] std::uint16_t parse_strict_port(std::string_view text) {
  if (text.empty() || text.size() > 5U) {
    throw std::invalid_argument("invalid stream port: " + std::string{text});
  }
  std::uint32_t value = 0U;
  for (const char ch : text) {
    if (ch < '0' || ch > '9') {
      throw std::invalid_argument("invalid stream port: " + std::string{text});
    }
    value = value * 10U + static_cast<std::uint32_t>(ch - '0');
  }
  if (value == 0U || value > 65535U) {
    throw std::invalid_argument("stream port must be in [1, 65535]: " +
                                std::string{text});
  }
  return static_cast<std::uint16_t>(value);
}

void validate_mjpeg_config(const MjpegStreamConfig& config) {
  if (!is_valid_ipv4_address(config.bind_address)) {
    throw std::invalid_argument(
        "MJPEG stream bind_address must be a valid IPv4 address: " +
        config.bind_address);
  }
  if (config.jpeg_quality < 1 || config.jpeg_quality > 100) {
    throw std::invalid_argument(
        "MJPEG stream jpeg_quality must be in [1, 100]");
  }
  if (config.max_clients == 0U) {
    throw std::invalid_argument("MJPEG stream max_clients must be >= 1");
  }
}

void validate_bgr8_frame_for_stream(const Frame& frame) {
  if (!frame.is_valid()) {
    throw std::invalid_argument("MJPEG stream requires a valid frame");
  }
  if (!frame.has_pixels() || frame.pixel_format != PixelFormat::bgr8) {
    throw std::invalid_argument(
        "MJPEG stream requires a BGR8 frame with owned pixels");
  }
}

#if defined(UAV_HAS_OPENCV) && UAV_HAS_OPENCV

#ifdef _WIN32
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;

void close_socket(SocketHandle fd) noexcept {
  if (fd != kInvalidSocket) {
    ::closesocket(fd);
  }
}

void set_socket_timeouts(SocketHandle fd, int timeout_ms) noexcept {
  const DWORD value = static_cast<DWORD>(timeout_ms);
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char*>(&value), sizeof(value));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO,
               reinterpret_cast<const char*>(&value), sizeof(value));
}

bool send_all(SocketHandle fd, const std::uint8_t* data, std::size_t size) {
  std::size_t sent_total = 0U;
  while (sent_total < size) {
    const int chunk = static_cast<int>(std::min<std::size_t>(
        size - sent_total,
        static_cast<std::size_t>(std::numeric_limits<int>::max())));
    const int n = ::send(
        fd, reinterpret_cast<const char*>(data + sent_total), chunk, 0);
    if (n <= 0) {
      return false;
    }
    sent_total += static_cast<std::size_t>(n);
  }
  return true;
}

class SocketSubsystemGuard {
 public:
  SocketSubsystemGuard() {
    WSADATA data{};
    if (::WSAStartup(MAKEWORD(2, 2), &data) != 0) {
      throw std::runtime_error("WSAStartup failed for MJPEG stream server");
    }
  }
  ~SocketSubsystemGuard() { ::WSACleanup(); }
  SocketSubsystemGuard(const SocketSubsystemGuard&) = delete;
  SocketSubsystemGuard& operator=(const SocketSubsystemGuard&) = delete;
};

#else

using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;

void close_socket(SocketHandle fd) noexcept {
  if (fd != kInvalidSocket) {
    ::close(fd);
  }
}

void set_socket_timeouts(SocketHandle fd, int timeout_ms) noexcept {
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

bool send_all(SocketHandle fd, const std::uint8_t* data, std::size_t size) {
  std::size_t sent_total = 0U;
  while (sent_total < size) {
    const ssize_t n =
        ::send(fd, data + sent_total, size - sent_total, MSG_NOSIGNAL);
    if (n <= 0) {
      return false;
    }
    sent_total += static_cast<std::size_t>(n);
  }
  return true;
}

class SocketSubsystemGuard {
 public:
  SocketSubsystemGuard() = default;
  ~SocketSubsystemGuard() = default;
  SocketSubsystemGuard(const SocketSubsystemGuard&) = delete;
  SocketSubsystemGuard& operator=(const SocketSubsystemGuard&) = delete;
};

#endif

bool send_text(SocketHandle fd, std::string_view text) {
  return send_all(fd, reinterpret_cast<const std::uint8_t*>(text.data()),
                  text.size());
}

#endif

}  // namespace

bool is_valid_ipv4_address(std::string_view address) noexcept {
  if (address.empty()) {
    return false;
  }
  int octets = 0;
  std::size_t pos = 0U;
  while (pos < address.size()) {
    const std::size_t dot = address.find('.', pos);
    const std::size_t end = dot == std::string_view::npos ? address.size() : dot;
    const std::string_view part = address.substr(pos, end - pos);
    if (part.empty() || part.size() > 3U) {
      return false;
    }
    int value = 0;
    for (const char ch : part) {
      if (ch < '0' || ch > '9') {
        return false;
      }
      value = value * 10 + (ch - '0');
    }
    if (value > 255) {
      return false;
    }
    ++octets;
    if (dot == std::string_view::npos) {
      break;
    }
    pos = dot + 1U;
    if (pos == address.size()) {
      return false;
    }
  }
  return octets == 4;
}

StreamEndpoint parse_stream_endpoint(std::string_view spec) {
  if (spec.empty()) {
    throw std::invalid_argument("--stream-mjpeg endpoint must not be empty");
  }
  const std::size_t colon = spec.find(':');
  if (colon == std::string_view::npos) {
    return StreamEndpoint{
        .bind_address = "127.0.0.1",
        .port = parse_strict_port(spec),
    };
  }
  if (spec.find(':', colon + 1U) != std::string_view::npos) {
    throw std::invalid_argument("invalid --stream-mjpeg endpoint: " +
                                std::string{spec});
  }
  const std::string_view raw_host = spec.substr(0U, colon);
  const std::string_view raw_port = spec.substr(colon + 1U);
  if (raw_host.empty()) {
    throw std::invalid_argument(
        "--stream-mjpeg host must not be empty before ':'");
  }
  std::string host{raw_host};
  if (raw_host == "localhost") {
    host = "127.0.0.1";
  } else if (!is_valid_ipv4_address(raw_host)) {
    throw std::invalid_argument(
        "--stream-mjpeg host must be an IPv4 address or 'localhost': " + host);
  }
  return StreamEndpoint{
      .bind_address = std::move(host),
      .port = parse_strict_port(raw_port),
  };
}

std::optional<std::string> parse_http_request_target(std::string_view request) {
  const std::size_t line_end = request.find("\r\n");
  const std::string_view first_line =
      line_end == std::string_view::npos ? request : request.substr(0U, line_end);
  const std::size_t first_space = first_line.find(' ');
  if (first_space == std::string_view::npos) {
    return std::nullopt;
  }
  const std::string_view method = first_line.substr(0U, first_space);
  if (method != "GET") {
    return std::nullopt;
  }
  const std::size_t second_space = first_line.find(' ', first_space + 1U);
  if (second_space == std::string_view::npos) {
    return std::nullopt;
  }
  const std::string_view target =
      first_line.substr(first_space + 1U, second_space - first_space - 1U);
  const std::string_view version = first_line.substr(second_space + 1U);
  if (target.empty() || !target.starts_with('/') ||
      !version.starts_with("HTTP/1.")) {
    return std::nullopt;
  }
  const std::size_t query_pos = target.find('?');
  return std::string{query_pos == std::string_view::npos
                         ? target
                         : target.substr(0U, query_pos)};
}

std::string format_mjpeg_http_response_header(std::string_view boundary) {
  std::ostringstream out;
  out << "HTTP/1.1 200 OK\r\n"
      << "Cache-Control: no-cache, no-store, must-revalidate\r\n"
      << "Pragma: no-cache\r\n"
      << "Connection: close\r\n"
      << "Content-Type: multipart/x-mixed-replace; boundary=" << boundary
      << "\r\n\r\n";
  return out.str();
}

std::vector<std::uint8_t> format_mjpeg_frame_part(
    std::span<const std::uint8_t> jpeg_bytes,
    std::string_view boundary) {
  std::ostringstream header;
  header << "--" << boundary << "\r\n"
         << "Content-Type: image/jpeg\r\n"
         << "Content-Length: " << jpeg_bytes.size() << "\r\n\r\n";
  const std::string header_str = header.str();
  std::vector<std::uint8_t> part;
  part.reserve(header_str.size() + jpeg_bytes.size() + 2U);
  part.insert(part.end(), header_str.begin(), header_str.end());
  part.insert(part.end(), jpeg_bytes.begin(), jpeg_bytes.end());
  part.push_back(static_cast<std::uint8_t>('\r'));
  part.push_back(static_cast<std::uint8_t>('\n'));
  return part;
}

std::string format_mjpeg_index_html_response() {
  constexpr std::string_view html =
      "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
      "<title>UAV Tracker Live Overlay</title>"
      "<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;"
      "display:flex;flex-direction:column;align-items:center;padding:12px}"
      "img{max-width:100%;height:auto;border:1px solid #333}</style></head>"
      "<body><h3>UAV Tracker Live Overlay</h3>"
      "<img src=\"/stream\" alt=\"MJPEG stream\"></body></html>\n";
  std::ostringstream out;
  out << "HTTP/1.1 200 OK\r\n"
      << "Content-Type: text/html; charset=utf-8\r\n"
      << "Content-Length: " << html.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << html;
  return out.str();
}

#if defined(UAV_HAS_OPENCV) && UAV_HAS_OPENCV

struct MjpegStreamVisualizer::Impl {
  SocketSubsystemGuard socket_guard{};
  MjpegStreamConfig config{};
  SocketHandle listen_fd{kInvalidSocket};
  std::uint16_t bound_port{};
  std::atomic<bool> stop_requested{false};
  std::atomic<std::size_t> active_clients{0U};
  std::atomic<std::size_t> frames_streamed{0U};
  std::atomic<std::size_t> frames_skipped_idle{0U};
  std::mutex clients_mutex{};
  std::vector<SocketHandle> clients{};
  std::thread accept_thread{};

  void handle_client(SocketHandle client_fd) {
    set_socket_timeouts(client_fd, 500);
    char buffer[2048]{};
    const int received =
        static_cast<int>(::recv(client_fd, buffer, sizeof(buffer) - 1U, 0));
    if (received <= 0) {
      close_socket(client_fd);
      return;
    }
    const std::string_view request{buffer, static_cast<std::size_t>(received)};
    const auto target = parse_http_request_target(request);
    if (!target.has_value()) {
      static_cast<void>(send_text(
          client_fd,
          "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n"
          "Connection: close\r\n\r\n"));
      close_socket(client_fd);
      return;
    }

    if (*target == "/") {
      static_cast<void>(
          send_text(client_fd, format_mjpeg_index_html_response()));
      close_socket(client_fd);
      return;
    }
    if (*target == "/health") {
      static_cast<void>(send_text(
          client_fd,
          "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 3\r\n"
          "Connection: close\r\n\r\nok\n"));
      close_socket(client_fd);
      return;
    }
    if (*target != "/stream") {
      static_cast<void>(send_text(
          client_fd,
          "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n"
          "Connection: close\r\n\r\n"));
      close_socket(client_fd);
      return;
    }

    {
      std::lock_guard<std::mutex> lock{clients_mutex};
      if (clients.size() >= config.max_clients) {
        static_cast<void>(send_text(
            client_fd,
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n"
            "Connection: close\r\n\r\n"));
        close_socket(client_fd);
        return;
      }
      set_socket_timeouts(client_fd, 1000);
      const std::string header =
          format_mjpeg_http_response_header(kMjpegBoundary);
      if (!send_text(client_fd, header)) {
        close_socket(client_fd);
        return;
      }
      clients.push_back(client_fd);
      active_clients.store(clients.size(), std::memory_order_release);
    }
  }

  void accept_loop() {
    while (!stop_requested.load(std::memory_order_acquire)) {
#ifdef _WIN32
      WSAPOLLFD pfd{};
      pfd.fd = listen_fd;
      pfd.events = POLLRDNORM;
      const int ready = ::WSAPoll(&pfd, 1U, 50);
#else
      pollfd pfd{};
      pfd.fd = listen_fd;
      pfd.events = POLLIN;
      const int ready = ::poll(&pfd, 1U, 50);
#endif
      if (ready <= 0) {
        continue;
      }
      if (stop_requested.load(std::memory_order_acquire)) {
        break;
      }
      sockaddr_in client_addr{};
#ifdef _WIN32
      int addr_len = sizeof(client_addr);
#else
      socklen_t addr_len = sizeof(client_addr);
#endif
      const SocketHandle client_fd = ::accept(
          listen_fd, reinterpret_cast<sockaddr*>(&client_addr), &addr_len);
      if (client_fd != kInvalidSocket) {
        handle_client(client_fd);
      }
    }
  }

  void stop_server() noexcept {
    stop_requested.store(true, std::memory_order_release);
    if (accept_thread.joinable()) {
      accept_thread.join();
    }
    if (listen_fd != kInvalidSocket) {
      close_socket(listen_fd);
      listen_fd = kInvalidSocket;
    }
    std::lock_guard<std::mutex> lock{clients_mutex};
    for (const SocketHandle fd : clients) {
      close_socket(fd);
    }
    clients.clear();
    active_clients.store(0U, std::memory_order_release);
  }
};

MjpegStreamVisualizer::MjpegStreamVisualizer(MjpegStreamConfig config)
    : impl_(std::make_unique<Impl>()) {
  validate_mjpeg_config(config);
  impl_->config = std::move(config);

  const SocketHandle fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (fd == kInvalidSocket) {
    throw std::runtime_error("failed to create MJPEG server socket");
  }
  const int reuse = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char*>(&reuse), sizeof(reuse));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(impl_->config.port);
  if (::inet_pton(AF_INET, impl_->config.bind_address.c_str(),
                  &addr.sin_addr) != 1) {
    close_socket(fd);
    throw std::invalid_argument("invalid IPv4 bind_address: " +
                                impl_->config.bind_address);
  }
  if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
    close_socket(fd);
    throw std::runtime_error("failed to bind MJPEG server to " +
                             impl_->config.bind_address + ":" +
                             std::to_string(impl_->config.port));
  }
  if (::listen(fd, 8) != 0) {
    close_socket(fd);
    throw std::runtime_error("failed to listen on MJPEG server socket");
  }

  sockaddr_in bound{};
#ifdef _WIN32
  int bound_len = sizeof(bound);
#else
  socklen_t bound_len = sizeof(bound);
#endif
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &bound_len) != 0) {
    close_socket(fd);
    throw std::runtime_error("failed to query bound MJPEG server port");
  }

  impl_->listen_fd = fd;
  impl_->bound_port = ntohs(bound.sin_port);
  impl_->accept_thread = std::thread([impl = impl_.get()] {
    impl->accept_loop();
  });
}

MjpegStreamVisualizer::~MjpegStreamVisualizer() { stop(); }

MjpegStreamVisualizer::MjpegStreamVisualizer(MjpegStreamVisualizer&&) noexcept =
    default;
MjpegStreamVisualizer& MjpegStreamVisualizer::operator=(
    MjpegStreamVisualizer&&) noexcept = default;

void MjpegStreamVisualizer::on_frame(const Frame& frame,
                                     std::span<const Detection> detections,
                                     std::span<const Track> tracks,
                                     const FrameMetrics& metrics) {
  validate_bgr8_frame_for_stream(frame);
  if (!impl_ || impl_->stop_requested.load(std::memory_order_acquire)) {
    return;
  }
  if (impl_->active_clients.load(std::memory_order_acquire) == 0U) {
    impl_->frames_skipped_idle.fetch_add(1U, std::memory_order_relaxed);
    return;
  }

  const auto jpeg =
      encode_overlay_jpeg(frame, detections, tracks, metrics,
                          impl_->config.overlay, impl_->config.jpeg_quality);
  const auto part = format_mjpeg_frame_part(jpeg, kMjpegBoundary);

  bool sent_to_any = false;
  {
    std::lock_guard<std::mutex> lock{impl_->clients_mutex};
    std::vector<SocketHandle> remaining;
    remaining.reserve(impl_->clients.size());
    for (const SocketHandle fd : impl_->clients) {
      if (send_all(fd, part.data(), part.size())) {
        remaining.push_back(fd);
        sent_to_any = true;
      } else {
        close_socket(fd);
      }
    }
    impl_->clients = std::move(remaining);
    impl_->active_clients.store(impl_->clients.size(),
                                std::memory_order_release);
  }
  if (sent_to_any) {
    impl_->frames_streamed.fetch_add(1U, std::memory_order_relaxed);
  } else {
    impl_->frames_skipped_idle.fetch_add(1U, std::memory_order_relaxed);
  }
}

void MjpegStreamVisualizer::stop() noexcept {
  if (impl_) {
    impl_->stop_server();
  }
}

const std::string& MjpegStreamVisualizer::bind_address() const noexcept {
  static const std::string empty{};
  return impl_ ? impl_->config.bind_address : empty;
}

std::uint16_t MjpegStreamVisualizer::bound_port() const noexcept {
  return impl_ ? impl_->bound_port : 0U;
}

std::size_t MjpegStreamVisualizer::active_clients() const noexcept {
  return impl_ ? impl_->active_clients.load(std::memory_order_acquire) : 0U;
}

std::size_t MjpegStreamVisualizer::frames_streamed() const noexcept {
  return impl_ ? impl_->frames_streamed.load(std::memory_order_relaxed) : 0U;
}

std::size_t MjpegStreamVisualizer::frames_skipped_idle() const noexcept {
  return impl_ ? impl_->frames_skipped_idle.load(std::memory_order_relaxed)
               : 0U;
}

bool MjpegStreamVisualizer::is_compiled_with_opencv() noexcept { return true; }

#else

struct MjpegStreamVisualizer::Impl {
  std::string bind_address{};
};

MjpegStreamVisualizer::MjpegStreamVisualizer(MjpegStreamConfig config) {
  validate_mjpeg_config(config);
  throw std::runtime_error(
      "MjpegStreamVisualizer requires building with OpenCV enabled "
      "(UAV_ENABLE_OPENCV=ON)");
}

MjpegStreamVisualizer::~MjpegStreamVisualizer() = default;
MjpegStreamVisualizer::MjpegStreamVisualizer(MjpegStreamVisualizer&&) noexcept =
    default;
MjpegStreamVisualizer& MjpegStreamVisualizer::operator=(
    MjpegStreamVisualizer&&) noexcept = default;

void MjpegStreamVisualizer::on_frame(const Frame& frame,
                                     std::span<const Detection>,
                                     std::span<const Track>,
                                     const FrameMetrics&) {
  validate_bgr8_frame_for_stream(frame);
  throw std::runtime_error(
      "MjpegStreamVisualizer requires building with OpenCV enabled "
      "(UAV_ENABLE_OPENCV=ON)");
}

void MjpegStreamVisualizer::stop() noexcept {}

const std::string& MjpegStreamVisualizer::bind_address() const noexcept {
  static const std::string empty{};
  return impl_ ? impl_->bind_address : empty;
}

std::uint16_t MjpegStreamVisualizer::bound_port() const noexcept { return 0U; }
std::size_t MjpegStreamVisualizer::active_clients() const noexcept { return 0U; }
std::size_t MjpegStreamVisualizer::frames_streamed() const noexcept {
  return 0U;
}
std::size_t MjpegStreamVisualizer::frames_skipped_idle() const noexcept {
  return 0U;
}
bool MjpegStreamVisualizer::is_compiled_with_opencv() noexcept { return false; }

#endif

}  // namespace uav
