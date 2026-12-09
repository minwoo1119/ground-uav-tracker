"""Batch end-to-end evaluation runner for uav-tracker + TrackEval + latency CSV.

Runs the C++ ``uav-tracker`` executable over a list of sequences (either from
``--sequences`` or a split text file such as ``test_videos.txt``), evaluates
each MOT output with ``evaluate_tracking.py`` (TrackEval 1.3.0), parses the
7-column latency CSV produced by ``--output-metrics``, and writes a consolidated
JSON report without overwriting existing experiment directories.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_tracking import EvaluationError, evaluate_tracking


EXPECTED_METRICS_HEADER = [
    "frame_id",
    "captured_at_us",
    "detection_count",
    "track_count",
    "detection_us",
    "tracking_us",
    "processing_us",
]


class BatchEvaluationError(ValueError):
    """Raised when batch evaluation arguments, inputs, or outputs are invalid."""


@dataclass(frozen=True)
class MetricsRow:
    frame_id: int
    captured_at_us: int
    detection_count: int
    track_count: int
    detection_us: int
    tracking_us: int
    processing_us: int


@dataclass(frozen=True)
class BatchEvalConfig:
    mode: str
    tracker_bin: Path
    mot_root: Path
    output_dir: Path
    sequences: tuple[str, ...]
    config_path: Path | None = None
    videos_dir: Path | None = None
    iou_threshold: float = 0.5
    save_overlay_video: bool = False
    extra_paths: tuple[Path, ...] = ()


def _validate_sequence_name(raw_name: str, source: str) -> str:
    name = raw_name.strip()
    if name.lower().endswith(".mp4"):
        name = name[:-4]
    if not name:
        raise BatchEvaluationError(f"{source}: sequence name must not be empty")
    if name in {".", ".."} or "/" in name or "\\" in name or ":" in name:
        raise BatchEvaluationError(
            f"{source}: unsafe sequence name (path separators forbidden): {name!r}"
        )
    return name


def load_sequence_names(
    *,
    sequences: Sequence[str] | None = None,
    split_file: Path | None = None,
    max_sequences: int | None = None,
) -> list[str]:
    if bool(sequences) == (split_file is not None):
        raise BatchEvaluationError(
            "specify exactly one of --sequences or --split-file"
        )
    if max_sequences is not None and max_sequences < 1:
        raise BatchEvaluationError("--max-sequences must be >= 1")

    raw_entries: list[tuple[str, str]] = []
    if split_file is not None:
        split_path = Path(split_file)
        if not split_path.is_file():
            raise BatchEvaluationError(f"split file not found: {split_path}")
        try:
            lines = split_path.read_text(encoding="utf-8-sig").splitlines()
        except OSError as error:
            raise BatchEvaluationError(
                f"failed to read split file: {split_path}"
            ) from error
        for line_no, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            raw_entries.append((stripped, f"{split_path}:{line_no}"))
    else:
        assert sequences is not None
        for idx, item in enumerate(sequences, start=1):
            raw_entries.append((item, f"--sequences[{idx}]"))

    resolved: list[str] = []
    seen: set[str] = set()
    for raw_name, source in raw_entries:
        name = _validate_sequence_name(raw_name, source)
        if name in seen:
            continue
        seen.add(name)
        resolved.append(name)

    if not resolved:
        raise BatchEvaluationError("no sequences were selected for evaluation")
    if max_sequences is not None:
        resolved = resolved[:max_sequences]
    return resolved


def _parse_int_cell(raw_value: str, field: str, location: str, *, minimum: int) -> int:
    text = raw_value.strip()
    try:
        value = int(text)
    except ValueError as error:
        raise BatchEvaluationError(
            f"{location}: {field} must be an integer, got {raw_value!r}"
        ) from error
    if value < minimum:
        raise BatchEvaluationError(
            f"{location}: {field} must be >= {minimum}, got {value}"
        )
    return value


def parse_metrics_csv(path: Path) -> list[MetricsRow]:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise BatchEvaluationError(f"metrics CSV not found: {csv_path}")

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            if header is None:
                raise BatchEvaluationError(f"{csv_path}: CSV file is empty")
            if [col.strip() for col in header] != EXPECTED_METRICS_HEADER:
                raise BatchEvaluationError(
                    f"{csv_path}: unexpected CSV header {header!r}; "
                    f"expected {EXPECTED_METRICS_HEADER!r}"
                )

            rows: list[MetricsRow] = []
            last_timestamp: int | None = None
            for line_no, raw_row in enumerate(reader, start=2):
                if not raw_row or all(not cell.strip() for cell in raw_row):
                    continue
                location = f"{csv_path}:{line_no}"
                if len(raw_row) != len(EXPECTED_METRICS_HEADER):
                    raise BatchEvaluationError(
                        f"{location}: expected {len(EXPECTED_METRICS_HEADER)} "
                        f"columns, got {len(raw_row)}"
                    )
                row = MetricsRow(
                    frame_id=_parse_int_cell(raw_row[0], "frame_id", location, minimum=1),
                    captured_at_us=_parse_int_cell(
                        raw_row[1], "captured_at_us", location, minimum=0
                    ),
                    detection_count=_parse_int_cell(
                        raw_row[2], "detection_count", location, minimum=0
                    ),
                    track_count=_parse_int_cell(
                        raw_row[3], "track_count", location, minimum=0
                    ),
                    detection_us=_parse_int_cell(
                        raw_row[4], "detection_us", location, minimum=0
                    ),
                    tracking_us=_parse_int_cell(
                        raw_row[5], "tracking_us", location, minimum=0
                    ),
                    processing_us=_parse_int_cell(
                        raw_row[6], "processing_us", location, minimum=0
                    ),
                )
                if last_timestamp is not None and row.captured_at_us < last_timestamp:
                    raise BatchEvaluationError(
                        f"{location}: captured_at_us decreased "
                        f"({row.captured_at_us} < {last_timestamp})"
                    )
                last_timestamp = row.captured_at_us
                rows.append(row)
    except OSError as error:
        raise BatchEvaluationError(f"failed to read metrics CSV: {csv_path}") from error

    return rows


def _nearest_rank(sorted_values: list[int], percentile: float) -> int:
    rank = max(1, math.ceil((percentile / 100.0) * len(sorted_values)))
    index = min(len(sorted_values) - 1, rank - 1)
    return sorted_values[index]


def compute_latency_stats(samples_us: Sequence[int]) -> dict[str, int | float]:
    if not samples_us:
        return {
            "min_us": 0,
            "mean_us": 0.0,
            "p50_us": 0,
            "p95_us": 0,
            "p99_us": 0,
            "max_us": 0,
        }
    ordered = sorted(int(v) for v in samples_us)
    return {
        "min_us": ordered[0],
        "mean_us": sum(ordered) / float(len(ordered)),
        "p50_us": _nearest_rank(ordered, 50.0),
        "p95_us": _nearest_rank(ordered, 95.0),
        "p99_us": _nearest_rank(ordered, 99.0),
        "max_us": ordered[-1],
    }


def summarize_metrics_rows(rows: Sequence[MetricsRow]) -> dict[str, Any]:
    return {
        "frame_count": len(rows),
        "total_detections": sum(row.detection_count for row in rows),
        "total_tracks": sum(row.track_count for row in rows),
        "total_processing_us": sum(row.processing_us for row in rows),
        "total_detection_us": sum(row.detection_us for row in rows),
        "total_tracking_us": sum(row.tracking_us for row in rows),
        "processing": compute_latency_stats([row.processing_us for row in rows]),
        "detection": compute_latency_stats([row.detection_us for row in rows]),
        "tracking": compute_latency_stats([row.tracking_us for row in rows]),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0.0 else 0.0


def aggregate_tracking_results(
    per_sequence_evals: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if not per_sequence_evals:
        raise BatchEvaluationError("cannot aggregate empty evaluation results")

    total_gt_dets = sum(item["sequence"]["ground_truth_detections"] for item in per_sequence_evals)
    total_trk_dets = sum(item["sequence"]["tracker_detections"] for item in per_sequence_evals)
    total_frames = sum(item["sequence"]["length"] for item in per_sequence_evals)

    tp = sum(item["metrics"]["CLEAR"]["true_positives"] for item in per_sequence_evals)
    fn = sum(item["metrics"]["CLEAR"]["false_negatives"] for item in per_sequence_evals)
    fp = sum(item["metrics"]["CLEAR"]["false_positives"] for item in per_sequence_evals)
    idsw = sum(item["metrics"]["CLEAR"]["identity_switches"] for item in per_sequence_evals)
    frag = sum(item["metrics"]["CLEAR"]["fragmentations"] for item in per_sequence_evals)
    mt = sum(item["metrics"]["CLEAR"]["mostly_tracked"] for item in per_sequence_evals)
    pt = sum(item["metrics"]["CLEAR"]["partially_tracked"] for item in per_sequence_evals)
    ml = sum(item["metrics"]["CLEAR"]["mostly_lost"] for item in per_sequence_evals)

    idtp = sum(item["metrics"]["Identity"]["IDTP"] for item in per_sequence_evals)
    idfp = sum(item["metrics"]["Identity"]["IDFP"] for item in per_sequence_evals)
    idfn = sum(item["metrics"]["Identity"]["IDFN"] for item in per_sequence_evals)

    mota = 1.0 - _safe_ratio(float(fn + fp + idsw), float(total_gt_dets)) if total_gt_dets > 0 else 0.0
    recall = _safe_ratio(float(tp), float(total_gt_dets))
    precision = _safe_ratio(float(tp), float(tp + fp))
    idf1 = _safe_ratio(float(2 * idtp), float(2 * idtp + idfp + idfn))
    idp = _safe_ratio(float(idtp), float(idtp + idfp))
    idr = _safe_ratio(float(idtp), float(idtp + idfn))

    count = float(len(per_sequence_evals))
    macro_mean = {
        "HOTA": sum(item["metrics"]["HOTA"]["HOTA"] for item in per_sequence_evals) / count,
        "DetA": sum(item["metrics"]["HOTA"]["DetA"] for item in per_sequence_evals) / count,
        "AssA": sum(item["metrics"]["HOTA"]["AssA"] for item in per_sequence_evals) / count,
        "LocA": sum(item["metrics"]["HOTA"]["LocA"] for item in per_sequence_evals) / count,
        "MOTA": sum(item["metrics"]["CLEAR"]["MOTA"] for item in per_sequence_evals) / count,
        "IDF1": sum(item["metrics"]["Identity"]["IDF1"] for item in per_sequence_evals) / count,
    }

    return {
        "sequence_count": len(per_sequence_evals),
        "total_gt_sequence_frames": total_frames,
        "total_ground_truth_detections": total_gt_dets,
        "total_tracker_detections": total_trk_dets,
        "micro_pooled": {
            "CLEAR": {
                "MOTA": mota,
                "recall": recall,
                "precision": precision,
                "true_positives": tp,
                "false_negatives": fn,
                "false_positives": fp,
                "identity_switches": idsw,
                "fragmentations": frag,
                "mostly_tracked": mt,
                "partially_tracked": pt,
                "mostly_lost": ml,
            },
            "Identity": {
                "IDF1": idf1,
                "IDP": idp,
                "IDR": idr,
                "IDTP": idtp,
                "IDFP": idfp,
                "IDFN": idfn,
            },
        },
        "macro_mean": macro_mean,
    }


def _default_subprocess_runner(
    command: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _validate_batch_config(config: BatchEvalConfig) -> None:
    if config.mode not in {"replay-mot", "video-inference"}:
        raise BatchEvaluationError(f"unsupported mode: {config.mode!r}")
    if not config.tracker_bin.is_file():
        raise BatchEvaluationError(f"uav-tracker binary not found: {config.tracker_bin}")
    if not config.mot_root.is_dir():
        raise BatchEvaluationError(f"MOT root directory not found: {config.mot_root}")
    if not config.sequences:
        raise BatchEvaluationError("at least one sequence is required")
    if not math.isfinite(config.iou_threshold) or not 0.0 < config.iou_threshold <= 1.0:
        raise BatchEvaluationError("IoU threshold must be in the range (0, 1]")

    if config.mode == "video-inference":
        if config.config_path is None or not config.config_path.is_file():
            raise BatchEvaluationError(
                f"video-inference mode requires an existing --config file: {config.config_path}"
            )
        if config.videos_dir is None or not config.videos_dir.is_dir():
            raise BatchEvaluationError(
                f"video-inference mode requires an existing --videos-dir directory: {config.videos_dir}"
            )
    else:
        if config.save_overlay_video:
            raise BatchEvaluationError(
                "--save-overlay-video is only supported with --mode video-inference"
            )

    if config.output_dir.exists():
        if not config.output_dir.is_dir():
            raise BatchEvaluationError(
                f"output path exists and is not a directory: {config.output_dir}"
            )
        if any(config.output_dir.iterdir()):
            raise BatchEvaluationError(
                f"output directory must be empty to avoid overwriting results: {config.output_dir}"
            )

    for extra_path in config.extra_paths:
        if not extra_path.is_dir():
            raise BatchEvaluationError(f"--extra-path directory not found: {extra_path}")

    for seq in config.sequences:
        seq_dir = config.mot_root / seq
        if not (seq_dir / "seqinfo.ini").is_file() or not (seq_dir / "gt" / "gt.txt").is_file():
            raise BatchEvaluationError(
                f"MOT sequence is missing seqinfo.ini or gt/gt.txt: {seq_dir}"
            )
        if config.mode == "video-inference":
            assert config.videos_dir is not None
            video_path = config.videos_dir / f"{seq}.mp4"
            if not video_path.is_file():
                raise BatchEvaluationError(f"video file not found for {seq}: {video_path}")


def run_batch_evaluation(
    config: BatchEvalConfig,
    *,
    runner: Callable[[list[str], dict[str, str]], subprocess.CompletedProcess[str]]
    | None = None,
) -> dict[str, Any]:
    _validate_batch_config(config)
    execute = runner or _default_subprocess_runner

    env = os.environ.copy()
    if config.extra_paths:
        prefix = os.pathsep.join(str(path) for path in config.extra_paths)
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{prefix}{os.pathsep}{existing_path}" if existing_path else prefix

    config.output_dir.mkdir(parents=True, exist_ok=True)
    scope = (
        "tracking_only_from_ground_truth_detections"
        if config.mode == "replay-mot"
        else "end_to_end_video_detector_and_tracker"
    )

    per_sequence_entries: list[dict[str, Any]] = []
    per_sequence_trackevals: list[dict[str, Any]] = []
    pooled_metric_rows: list[MetricsRow] = []

    for seq in config.sequences:
        seq_mot_dir = config.mot_root / seq
        seq_out_dir = config.output_dir / seq
        seq_out_dir.mkdir(parents=True, exist_ok=False)

        tracks_path = seq_out_dir / "tracks.txt"
        metrics_path = seq_out_dir / "metrics.csv"
        overlay_path: Path | None = None

        command = [str(config.tracker_bin)]
        if config.mode == "replay-mot":
            command.extend(
                [
                    "--replay-mot",
                    str(seq_mot_dir),
                    "--output-tracks",
                    str(tracks_path),
                    "--output-metrics",
                    str(metrics_path),
                ]
            )
        else:
            assert config.config_path is not None and config.videos_dir is not None
            video_path = config.videos_dir / f"{seq}.mp4"
            command.extend(
                [
                    "--config",
                    str(config.config_path),
                    "--input",
                    str(video_path),
                    "--output-tracks",
                    str(tracks_path),
                    "--output-metrics",
                    str(metrics_path),
                ]
            )
            if config.save_overlay_video:
                overlay_path = seq_out_dir / "overlay.avi"
                command.extend(["--output-video", str(overlay_path)])

        completed = execute(command, env)
        if completed.returncode != 0:
            stderr_summary = (completed.stderr or "").strip()
            raise BatchEvaluationError(
                f"uav-tracker failed for sequence {seq} "
                f"(exit={completed.returncode}): {stderr_summary}"
            )

        try:
            trackeval_result = evaluate_tracking(
                seq_mot_dir,
                tracks_path,
                config.iou_threshold,
                evaluation_scope=scope,
            )
        except EvaluationError as error:
            raise BatchEvaluationError(
                f"TrackEval failed for sequence {seq}: {error}"
            ) from error

        metric_rows = parse_metrics_csv(metrics_path)
        pooled_metric_rows.extend(metric_rows)
        latency_summary = summarize_metrics_rows(metric_rows)
        per_sequence_trackevals.append(trackeval_result)

        entry: dict[str, Any] = {
            "sequence": seq,
            "outputs": {
                "tracks": str(tracks_path),
                "metrics_csv": str(metrics_path),
                **({"overlay_video": str(overlay_path)} if overlay_path is not None else {}),
            },
            "tracking": trackeval_result,
            "latency": latency_summary,
        }
        if latency_summary["frame_count"] < trackeval_result["sequence"]["length"]:
            entry["partial_sequence_warning"] = (
                f"processed {latency_summary['frame_count']} of "
                f"{trackeval_result['sequence']['length']} GT frames "
                "(e.g., runtime.max_frames limit active)"
            )
        per_sequence_entries.append(entry)

    limitations = [
        "Ground-truth track IDs in MOT files are derived by the dataset converter, "
        "not provided by the original MATLAB labels.",
        "Latency metrics cover detect + update only and exclude video decoding, "
        "file I/O, and overlay encoding; do not report them as end-to-end FPS.",
        "No pass/fail acceptance threshold is enforced.",
    ]
    if config.mode == "replay-mot":
        limitations.insert(
            0,
            "replay-mot feeds ground-truth detections to the tracker; results measure "
            "tracking association only, not detector accuracy.",
        )
    else:
        limitations.insert(
            0,
            "TrackEval scores are class-agnostic bounding-box metrics; evaluate "
            "per-class COCO AP/Recall separately and verify whether the ONNX model is trained.",
        )

    summary_report: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": config.mode,
        "evaluation_scope": scope,
        "tool": per_sequence_trackevals[0]["tool"],
        "clear_identity_iou_threshold": config.iou_threshold,
        "inputs": {
            "tracker_bin": str(config.tracker_bin),
            "mot_root": str(config.mot_root),
            "config_path": str(config.config_path) if config.config_path else None,
            "videos_dir": str(config.videos_dir) if config.videos_dir else None,
            "sequences": list(config.sequences),
        },
        "aggregate_tracking": aggregate_tracking_results(per_sequence_trackevals),
        "aggregate_latency": summarize_metrics_rows(pooled_metric_rows),
        "sequences": per_sequence_entries,
        "limitations": limitations,
    }

    summary_path = config.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary_report


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run uav-tracker across multiple sequences, evaluate tracks with TrackEval, "
            "and aggregate per-frame latency CSV metrics."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("replay-mot", "video-inference"),
        required=True,
        help="Execution mode for uav-tracker",
    )
    parser.add_argument(
        "--tracker-bin",
        type=Path,
        required=True,
        help="Path to the built uav-tracker executable",
    )
    parser.add_argument(
        "--mot-root",
        type=Path,
        required=True,
        help="Directory containing MOT sequence folders (<seq>/seqinfo.ini + gt/gt.txt)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New or empty output directory for tracks, metrics CSVs, and summary.json",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=None,
        help="Explicit list of sequence names (mutually exclusive with --split-file)",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Text file listing one sequence name per line (e.g., test_videos.txt)",
    )
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Optional cap on the number of sequences to run",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Runtime YAML config file (required for --mode video-inference)",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=None,
        help="Directory containing <sequence>.mp4 files (required for --mode video-inference)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="CLEAR and Identity matching IoU threshold (default: 0.5)",
    )
    parser.add_argument(
        "--save-overlay-video",
        action="store_true",
        help="Also write overlay.avi per sequence (video-inference mode only)",
    )
    parser.add_argument(
        "--extra-path",
        type=Path,
        action="append",
        default=[],
        help="Directory prepended to PATH when invoking uav-tracker (repeatable, e.g., OpenCV bin)",
    )
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    options = parser.parse_args(arguments)
    try:
        seq_names = load_sequence_names(
            sequences=options.sequences,
            split_file=options.split_file,
            max_sequences=options.max_sequences,
        )
        config = BatchEvalConfig(
            mode=options.mode,
            tracker_bin=options.tracker_bin,
            mot_root=options.mot_root,
            output_dir=options.output_dir,
            sequences=tuple(seq_names),
            config_path=options.config,
            videos_dir=options.videos_dir,
            iou_threshold=options.iou_threshold,
            save_overlay_video=options.save_overlay_video,
            extra_paths=tuple(options.extra_path),
        )
        summary = run_batch_evaluation(config)
    except BatchEvaluationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
