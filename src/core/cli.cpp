#include "uav/core/cli.hpp"

#include <stdexcept>

namespace uav {
namespace {

[[nodiscard]] std::string require_value(
    std::span<const std::string_view> arguments,
    std::size_t& index,
    std::string_view option) {
  if (index + 1U >= arguments.size() || arguments[index + 1U].starts_with("-")) {
    throw std::invalid_argument(std::string{option} + " requires a value");
  }
  ++index;
  return std::string{arguments[index]};
}

}  // namespace

CliOptions parse_cli(std::span<const std::string_view> arguments) {
  if (arguments.empty()) {
    throw std::invalid_argument(
        "no arguments provided; use --help for usage");
  }

  if (arguments.size() == 1U) {
    if (arguments.front() == "--help" || arguments.front() == "-h") {
      return {.action = CliAction::show_help};
    }
    if (arguments.front() == "--version") {
      return {.action = CliAction::show_version};
    }
    if (arguments.front() == "self-check") {
      return {.action = CliAction::self_check};
    }
  }

  CliOptions options{};
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const auto argument = arguments[index];
    if (argument == "--config") {
      if (options.config_path.has_value()) {
        throw std::invalid_argument("--config may only be specified once");
      }
      options.config_path = require_value(arguments, index, argument);
    } else if (argument == "--input") {
      if (options.input_source.has_value()) {
        throw std::invalid_argument("--input may only be specified once");
      }
      options.input_source = require_value(arguments, index, argument);
    } else if (argument == "--replay-mot") {
      if (options.replay_mot_dir.has_value()) {
        throw std::invalid_argument("--replay-mot may only be specified once");
      }
      options.replay_mot_dir = require_value(arguments, index, argument);
      options.action = CliAction::replay_mot;
    } else if (argument == "--output-tracks") {
      if (options.output_tracks_path.has_value()) {
        throw std::invalid_argument(
            "--output-tracks may only be specified once");
      }
      options.output_tracks_path = require_value(arguments, index, argument);
    } else if (argument == "--output-video") {
      if (options.output_video_path.has_value()) {
        throw std::invalid_argument(
            "--output-video may only be specified once");
      }
      options.output_video_path = require_value(arguments, index, argument);
    } else if (argument == "--output-metrics") {
      if (options.output_metrics_path.has_value()) {
        throw std::invalid_argument(
            "--output-metrics may only be specified once");
      }
      options.output_metrics_path = require_value(arguments, index, argument);
    } else if (argument == "--stream-mjpeg") {
      if (options.stream_mjpeg_endpoint.has_value()) {
        throw std::invalid_argument(
            "--stream-mjpeg may only be specified once");
      }
      options.stream_mjpeg_endpoint = require_value(arguments, index, argument);
    } else {
      throw std::invalid_argument("unknown option: " + std::string{argument});
    }
  }

  if (options.action == CliAction::replay_mot) {
    if (options.config_path.has_value() || options.input_source.has_value()) {
      throw std::invalid_argument(
          "--replay-mot cannot be combined with --config or --input");
    }
    if (options.output_video_path.has_value()) {
      throw std::invalid_argument(
          "--output-video cannot be combined with --replay-mot "
          "(MOT replay frames have no pixel buffer)");
    }
    if (options.stream_mjpeg_endpoint.has_value()) {
      throw std::invalid_argument(
          "--stream-mjpeg cannot be combined with --replay-mot "
          "(MOT replay frames have no pixel buffer)");
    }
    return options;
  }

  if (!options.config_path.has_value()) {
    throw std::invalid_argument("missing required option: --config <path>");
  }
  if (!options.input_source.has_value()) {
    throw std::invalid_argument("missing required option: --input <source>");
  }
  return options;
}

std::string cli_usage() {
  return
      "Usage:\n"
      "  uav-tracker --help\n"
      "  uav-tracker --version\n"
      "  uav-tracker self-check\n"
      "  uav-tracker --replay-mot <mot-sequence-dir> "
      "[--output-tracks <path>] [--output-metrics <path>]\n"
      "  uav-tracker --config <path> --input <video> "
      "[--output-tracks <path>] [--output-video <path>] "
      "[--output-metrics <path>] [--stream-mjpeg <port|host:port>]\n"
      "\n"
      "Options:\n"
      "  --replay-mot <dir>  Replay a MOT Challenge sequence directory "
      "(seqinfo.ini + gt/gt.txt) through KalmanIoUTracker\n"
      "  --output-tracks <path>  Write tracks as MOTChallenge result rows\n"
      "  --output-video <path>   Write annotated overlay video (.avi/.mp4)\n"
      "  --output-metrics <path> Write per-frame latency metrics CSV (.csv)\n"
      "  --stream-mjpeg <port|host:port>  Serve live HTTP MJPEG overlay "
      "(default host: 127.0.0.1; use 0.0.0.0:<port> for LAN)\n"
      "  --config <path>     Strict runtime configuration file path\n"
      "  --input <video>     Video file path (camera and stream unsupported)\n";
}

}  // namespace uav
