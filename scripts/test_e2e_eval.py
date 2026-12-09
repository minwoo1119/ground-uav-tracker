"""Unit and stub-CLI integration tests for scripts/run_e2e_eval.py."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_e2e_eval import (
    BatchEvalConfig,
    BatchEvaluationError,
    MetricsRow,
    compute_latency_stats,
    load_sequence_names,
    main,
    parse_metrics_csv,
    run_batch_evaluation,
)


def _create_mot_sequence(root: Path, name: str, gt_lines: str, length: int = 2) -> Path:
    seq_dir = root / name
    (seq_dir / "gt").mkdir(parents=True)
    (seq_dir / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={name}\n"
        "frameRate=30\n"
        f"seqLength={length}\n"
        "imWidth=640\n"
        "imHeight=512\n",
        encoding="utf-8",
    )
    (seq_dir / "gt" / "gt.txt").write_text(gt_lines, encoding="utf-8")
    return seq_dir


class RunE2EEvalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.mot_root = self.root / "mot"
        self.videos_dir = self.root / "videos"
        self.videos_dir.mkdir()
        self.fake_bin = self.root / "uav-tracker-stub.exe"
        self.fake_bin.write_text("stub", encoding="utf-8")
        self.fake_config = self.root / "runtime.yaml"
        self.fake_config.write_text("runtime:\n  max_frames: 0\n", encoding="utf-8")

        _create_mot_sequence(
            self.mot_root,
            "SEQ_A",
            "1,1,10,20,30,40,1,-1,-1,-1\n"
            "2,1,12,20,30,40,1,-1,-1,-1\n",
            length=2,
        )
        _create_mot_sequence(
            self.mot_root,
            "SEQ_B",
            "1,1,50,60,20,20,1,-1,-1,-1\n"
            "2,1,54,60,20,20,1,-1,-1,-1\n",
            length=2,
        )
        (self.videos_dir / "SEQ_A.mp4").write_bytes(b"placeholder")
        (self.videos_dir / "SEQ_B.mp4").write_bytes(b"placeholder")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_load_sequence_names_from_split_and_validation(self) -> None:
        split_file = self.root / "test_videos.txt"
        split_file.write_text(
            "# comment\n\nSEQ_A.mp4\nSEQ_B\nSEQ_A\n", encoding="utf-8"
        )
        self.assertEqual(
            load_sequence_names(split_file=split_file), ["SEQ_A", "SEQ_B"]
        )
        self.assertEqual(
            load_sequence_names(split_file=split_file, max_sequences=1), ["SEQ_A"]
        )

        with self.assertRaisesRegex(BatchEvaluationError, "unsafe sequence name"):
            load_sequence_names(sequences=["../escape"])
        with self.assertRaisesRegex(BatchEvaluationError, "exactly one"):
            load_sequence_names(sequences=["SEQ_A"], split_file=split_file)

    def test_parse_metrics_csv_and_latency_stats(self) -> None:
        csv_path = self.root / "metrics.csv"
        csv_path.write_text(
            "frame_id,captured_at_us,detection_count,track_count,"
            "detection_us,tracking_us,processing_us\n"
            "1,0,1,1,400,100,500\n"
            "2,33333,2,1,800,200,1000\n",
            encoding="utf-8",
        )
        rows = parse_metrics_csv(csv_path)
        self.assertEqual(
            rows,
            [
                MetricsRow(1, 0, 1, 1, 400, 100, 500),
                MetricsRow(2, 33333, 2, 1, 800, 200, 1000),
            ],
        )

        samples = [i * 100 for i in range(1, 21)]
        stats = compute_latency_stats(list(reversed(samples)))
        self.assertEqual(stats["min_us"], 100)
        self.assertAlmostEqual(stats["mean_us"], 1050.0)
        self.assertEqual(stats["p50_us"], 1000)
        self.assertEqual(stats["p95_us"], 1900)
        self.assertEqual(stats["p99_us"], 2000)
        self.assertEqual(stats["max_us"], 2000)

        bad_header = self.root / "bad_header.csv"
        bad_header.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        with self.assertRaisesRegex(BatchEvaluationError, "unexpected CSV header"):
            parse_metrics_csv(bad_header)

        bad_ts = self.root / "bad_ts.csv"
        bad_ts.write_text(
            "frame_id,captured_at_us,detection_count,track_count,"
            "detection_us,tracking_us,processing_us\n"
            "1,100,0,0,10,5,15\n"
            "2,50,0,0,10,5,15\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(BatchEvaluationError, "captured_at_us decreased"):
            parse_metrics_csv(bad_ts)

    def test_replay_mot_batch_aggregates_tracking_and_latency(self) -> None:
        out_dir = self.root / "out_replay"

        def stub_runner(command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
            tracks_path = Path(command[command.index("--output-tracks") + 1])
            metrics_path = Path(command[command.index("--output-metrics") + 1])
            seq_name = Path(command[command.index("--replay-mot") + 1]).name
            if seq_name == "SEQ_A":
                # Perfect match (TP=2, FN=0, FP=0, IDSW=0)
                tracks_path.write_text(
                    "1,1,10,20,30,40,-1,-1,-1,-1\n"
                    "2,1,12,20,30,40,-1,-1,-1,-1\n",
                    encoding="utf-8",
                )
                metrics_path.write_text(
                    "frame_id,captured_at_us,detection_count,track_count,"
                    "detection_us,tracking_us,processing_us\n"
                    "1,0,1,1,10,20,30\n"
                    "2,33333,1,1,20,40,60\n",
                    encoding="utf-8",
                )
            else:
                # 1 missed detection (TP=1, FN=1, FP=0, IDSW=0 -> MOTA=0.5)
                tracks_path.write_text(
                    "1,1,50,60,20,20,-1,-1,-1,-1\n",
                    encoding="utf-8",
                )
                metrics_path.write_text(
                    "frame_id,captured_at_us,detection_count,track_count,"
                    "detection_us,tracking_us,processing_us\n"
                    "1,0,1,1,30,60,90\n"
                    "2,33333,0,0,40,80,120\n",
                    encoding="utf-8",
                )
            return subprocess.CompletedProcess(command, 0, stdout="ok\n", stderr="")

        config = BatchEvalConfig(
            mode="replay-mot",
            tracker_bin=self.fake_bin,
            mot_root=self.mot_root,
            output_dir=out_dir,
            sequences=("SEQ_A", "SEQ_B"),
        )
        report = run_batch_evaluation(config, runner=stub_runner)

        self.assertEqual(report["evaluation_scope"], "tracking_only_from_ground_truth_detections")
        self.assertTrue((out_dir / "summary.json").is_file())
        agg = report["aggregate_tracking"]
        self.assertEqual(agg["sequence_count"], 2)
        self.assertEqual(agg["total_ground_truth_detections"], 4)
        self.assertEqual(agg["micro_pooled"]["CLEAR"]["true_positives"], 3)
        self.assertEqual(agg["micro_pooled"]["CLEAR"]["false_negatives"], 1)
        self.assertAlmostEqual(agg["micro_pooled"]["CLEAR"]["MOTA"], 0.75)
        self.assertAlmostEqual(agg["macro_mean"]["MOTA"], 0.75)

        lat = report["aggregate_latency"]
        self.assertEqual(lat["frame_count"], 4)
        self.assertEqual(lat["total_processing_us"], 300)
        self.assertEqual(lat["processing"]["min_us"], 30)
        self.assertEqual(lat["processing"]["max_us"], 120)

        # Running again into non-empty output_dir must be rejected.
        with self.assertRaisesRegex(BatchEvaluationError, "must be empty"):
            run_batch_evaluation(config, runner=stub_runner)

    def test_video_inference_zero_detections_and_overlay_flag(self) -> None:
        out_dir = self.root / "out_video"
        observed_commands: list[list[str]] = []

        def stub_runner(command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
            observed_commands.append(command)
            tracks_path = Path(command[command.index("--output-tracks") + 1])
            metrics_path = Path(command[command.index("--output-metrics") + 1])
            overlay_path = Path(command[command.index("--output-video") + 1])
            tracks_path.write_text("", encoding="utf-8")
            metrics_path.write_text(
                "frame_id,captured_at_us,detection_count,track_count,"
                "detection_us,tracking_us,processing_us\n"
                "1,0,0,0,300000,10,300010\n",
                encoding="utf-8",
            )
            overlay_path.write_bytes(b"avi")
            return subprocess.CompletedProcess(command, 0, stdout="ok\n", stderr="")

        config = BatchEvalConfig(
            mode="video-inference",
            tracker_bin=self.fake_bin,
            mot_root=self.mot_root,
            output_dir=out_dir,
            sequences=("SEQ_A",),
            config_path=self.fake_config,
            videos_dir=self.videos_dir,
            save_overlay_video=True,
        )
        report = run_batch_evaluation(config, runner=stub_runner)
        self.assertEqual(report["evaluation_scope"], "end_to_end_video_detector_and_tracker")
        self.assertEqual(len(observed_commands), 1)
        self.assertIn("--output-video", observed_commands[0])
        self.assertIn("partial_sequence_warning", report["sequences"][0])
        self.assertEqual(report["aggregate_tracking"]["micro_pooled"]["CLEAR"]["true_positives"], 0)
        self.assertEqual(report["aggregate_tracking"]["micro_pooled"]["CLEAR"]["false_negatives"], 2)

    def test_subprocess_failure_and_cli_error_exit(self) -> None:
        out_dir = self.root / "out_fail"

        def failing_runner(command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                command, 3, stdout="", stderr="error: model load failed\n"
            )

        config = BatchEvalConfig(
            mode="replay-mot",
            tracker_bin=self.fake_bin,
            mot_root=self.mot_root,
            output_dir=out_dir,
            sequences=("SEQ_A",),
        )
        with self.assertRaisesRegex(BatchEvaluationError, "model load failed"):
            run_batch_evaluation(config, runner=failing_runner)

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(
                [
                    "--mode",
                    "replay-mot",
                    "--tracker-bin",
                    str(self.root / "missing.exe"),
                    "--mot-root",
                    str(self.mot_root),
                    "--output-dir",
                    str(self.root / "out_cli_err"),
                    "--sequences",
                    "SEQ_A",
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("uav-tracker binary not found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
