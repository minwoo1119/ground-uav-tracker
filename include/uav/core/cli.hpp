#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace uav {

enum class CliAction {
  run,
  replay_mot,
  show_help,
  show_version,
  self_check,
};

struct CliOptions {
  CliAction action{CliAction::run};
  std::optional<std::string> config_path{};
  std::optional<std::string> input_source{};
  std::optional<std::string> replay_mot_dir{};
  std::optional<std::string> output_tracks_path{};
  std::optional<std::string> output_video_path{};
  std::optional<std::string> output_metrics_path{};
  std::optional<std::string> stream_mjpeg_endpoint{};
};

[[nodiscard]] CliOptions parse_cli(std::span<const std::string_view> arguments);
[[nodiscard]] std::string cli_usage();

}  // namespace uav
