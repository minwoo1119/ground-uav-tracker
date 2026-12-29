# 시스템 종합 개요: 현재 구현 현황·아키텍처·핵심 로직

이 문서는 PR #32(`main` 최신 기준)까지 완료된 **지상 고정 RGB 카메라 소형 UAV 탐지·추적 시스템**의 전체 아키텍처, 모듈 경계, 데이터 계약 및 핵심 알고리즘 로직을 코드 기준으로 정리한 기술 기준서입니다.

> **주의 (검증 범위의 경계)**
> 현재 Windows 개발 PC에는 NVIDIA CUDA GPU와 Jetson Orin Nano 장비가 없습니다. 따라서 C++ 추론·추적·시각화·지연 로깅·배치 평가 파이프라인은 **미학습 CPU smoke ONNX(`yolox_smoke.onnx`)**와 **GT detection replay** 기준으로 구조·계약·회귀 검증만 완료되었습니다. 실제 검출 정확도(mAP/Recall)와 실시간 FPS/전력 성능은 아직 측정되지 않았습니다.

---

## 1. 구현 현황 요약

| 계층 | 구현 완료 (PR #1 ~ #32) | 미구현 / 하드웨어 대기 |
|---|---|---|
| **오프라인 데이터셋 (Python)** | DroneDetectionThesis RGB 285개 다운로드(SHA-1 검증), 순수 Python MCOS `.mat` 열 우선 파서, 4클래스(`AIRPLANE/BIRD/DRONE/HELICOPTER`), 시퀀스 단위 계층화 70/15/15 분할, 전역 고유 파생 Track ID, YOLO/MOT/COCO(89,233장·96,245박스) 변환 | IR 센서 학습 파이프라인, 추가 공개 데이터셋(Anti-UAV, Drone-vs-Bird) 통합 |
| **모델 학습·Export (Python)** | YOLOX-s 4클래스 `640×640` 학습(`train_yolox.py`), COCO 평가(`evaluate_yolox.py`), ONNX opset 18 export(`export_yolox_onnx.py`), CPU smoke 검증(`yolox_smoke.py`), CPU/CUDA 12.8 requirements 분리 | CUDA GPU 전체 epoch 학습, val/test AP·소형 Recall·Drone/Bird 혼동 행렬 측정, 1280/tiling 비교 |
| **C++20 영상 입력** | `IFrameSource`, `MotSequenceFrameSource`(metadata-only), `OpenCvFrameSource`(OpenCV 4.11.0, owned BGR8 복사, `fps()`/`image_size()` 조회) | USB/CSI 카메라, RTSP, GStreamer/NVDEC 입력, GPU zero-copy 버퍼 |
| **C++20 검출기** | `IDetector`, `MotReplayDetector`, 순수 C++ `preprocess_yolox_bgr`, `OnnxYoloXDetector`(ONNX Runtime 1.23.2 CPU), `YoloXPostprocessor`(stride 8/16/32 decode + NMS) | `TensorRtYoloXDetector`(`UAV_ENABLE_TENSORRT=ON`), CUDA 전처리, 추론 주기(skip/async) |
| **C++20 추적기** | `ITracker`, 2D 등속 `KalmanBoxFilter` + 탐욕적 IoU 매칭 `KalmanIoUTracker`(`tentative/confirmed/lost/removed`) | 헝가리안 매칭, 외형(ReID)/Optical Flow 보강, 다중 클래스 제약 정책 비교 |
| **C++20 출력·시각화·텔레메트리** | `ITrackSink`(`MotTrackWriter`), `IFrameObserver`(`CompositeFrameObserver`, `OpenCvVideoVisualizer`, `MjpegStreamVisualizer` 원격 HTTP MJPEG + 순수 C++ `overlay.cpp`), `IMetricsSink`(`MetricsAggregator` + `CsvMetricsWriter` 7열 CSV) | 로컬 GUI 창(`cv::imshow`), 추적 궤적(trail), Jetson NVENC RTSP, 하드웨어 리소스(CPU/GPU/전력/온도) 프로파일링 |
| **CLI·설정·배치 평가** | strict 2단계 설정 파서(`runtime_config.cpp`), `uav-tracker` CLI(`self-check`, `--replay-mot`, `--config --input`, `--output-tracks`, `--output-video`, `--output-metrics`), TrackEval 1.3.0 단일(`evaluate_tracking.py`)·종단 배치 평가 러너(`run_e2e_eval.py`) | 학습 완료 ONNX 기준 `test_videos.txt` 42시퀀스 전수 평가, 성능 합격 기준(TBD) |

---

## 2. 전체 시스템 아키텍처

오프라인 학습·평가 도구(Python)와 실시간 추론·추적 런타임(C++20)을 명확히 분리하고, **ONNX 모델 파일**과 **MOTChallenge 텍스트/CSV 결과**를 교환 경계로 삼습니다.

```text
[오프라인 Python 계층 (scripts/, training/)]
  원본 RGB .mp4 + *_LABELS.mat + Video_dataset_description.xlsx
    ├─ mcos_parser.py / metadata_parser.py / video_probe.py
    └─ convert_dataset.py -> dataset_master.json + splits (70/15/15)
         ├─ export_coco.py -> COCO dataset (train2017/val2017/test2017)
         │    └─ train_yolox.py (CUDA) -> best_ckpt.pth -> evaluate_yolox.py (AP/AR)
         │                                               -> export_yolox_onnx.py -> yolox_s_uav.onnx
         └─ export-mot -> MOT sequences (seqinfo.ini + gt/gt.txt)
                                                              |
 ======================== [교환 경계: ONNX / MOT / CSV] =========================
                                                              v
[C++20 런타임 계층 (include/uav/, src/, apps/uav_tracker_main.cpp)]
  CLI (cli.cpp) + Strict Config Loader (runtime_config.cpp)
    └─ TrackingPipeline (pipeline.cpp)
         1) IFrameSource::next() ─────────────────────> Frame (id, captured_at, size, [BGR8 pixels])
              ├─ MotSequenceFrameSource (metadata)
              └─ OpenCvFrameSource (OpenCV, 선택)
         2) IDetector::detect(frame) ─────────────────> Detection[] (class_id, conf, bbox, name)
              ├─ MotReplayDetector (gt/gt.txt)
              ├─ OnnxYoloXDetector (ORT CPU, 선택)
              │    └─ preprocess_yolox_bgr -> ORT Session -> YoloXPostprocessor
              └─ [향후] TensorRtYoloXDetector (Jetson)
         3) ITracker::update(frame, detections) ──────> Track[] (id, bbox, state, age, missed)
              └─ KalmanIoUTracker (KalmanBoxFilter + Greedy IoU)
         4) 출력/관측 포트 (detect + update 시간 측정 이후 호출)
              ├─ ITrackSink     -> MotTrackWriter         (--output-tracks .txt)
              ├─ IMetricsSink   -> MetricsAggregator      (콘솔 p50/p95/max 요약)
              │                      └─ CsvMetricsWriter  (--output-metrics .csv)
              └─ IFrameObserver -> OpenCvVideoVisualizer  (--output-video .avi/.mp4)
                                                              |
 ======================== [오프라인 정량 평가 (scripts/)] =======================
                                                              v
  run_e2e_eval.py -> uav-tracker 다중 시퀀스 실행
                   -> evaluate_tracking.py (TrackEval 1.3.0: HOTA / CLEAR / Identity)
                   -> 7열 지연 CSV 파싱 + micro/macro 집계 -> summary.json
```

### 2.1 디렉터리 및 모듈 책임

| 경로 | 언어 | 핵심 책임 |
|---|---|---|
| `include/uav/core/`, `src/core/` | C++20 | 공용 데이터 타입(`types`), CLI 파싱(`cli`), strict 설정 로더(`runtime_config`), 파이프라인 실행(`pipeline`) |
| `include/uav/video/`, `src/video/` | C++20 | `IFrameSource`, `MotSequenceFrameSource`, 선택적 `OpenCvFrameSource` |
| `include/uav/detection/`, `src/detection/` | C++20 | `IDetector`, `MotReplayDetector`, `preprocess_yolox_bgr`, `YoloXPostprocessor`, 선택적 `OnnxYoloXDetector` |
| `include/uav/tracking/`, `src/tracking/` | C++20 | `ITracker`, `KalmanBoxFilter`, `KalmanIoUTracker` |
| `include/uav/telemetry/`, `src/telemetry/` | C++20 | `ITrackSink`, `IMetricsSink`, `IFrameObserver`, `MotTrackWriter`, `MetricsAggregator`, `CsvMetricsWriter` |
| `include/uav/visualization/`, `src/visualization/` | C++20 | 순수 C++ `overlay`(클램핑·포맷·색상·경로 검증), 선택적 `OpenCvVideoVisualizer` / `render_overlay_bgr` |
| `apps/uav_tracker_main.cpp` | C++20 | 실행 진입점 및 어댑터 조립(`self-check`, `--replay-mot`, `--config --input`) |
| `tests/` | C++20 | `test_main.cpp`(코어/추적/시각화/메트릭 단위 테스트 21종), `test_onnx_detector.cpp`(실제 ONNX/OpenCV 통합 테스트) |
| `scripts/`, `training/` | Python | 데이터 파싱·변환·분할·COCO/YOLO/MOT export, YOLOX-s 학습/평가/ONNX export, TrackEval 단일·배치 평가 |

---

## 3. 핵심 데이터 계약 (`include/uav/core/types.hpp`, `metrics_sink.hpp`)

- **`Frame`**
  - 필드: `FrameId id`, `Timestamp captured_at`(마이크로초), `ImageSize image_size`, `PixelFormat pixel_format`(`none` 또는 `bgr8`), `row_stride_bytes`, `std::vector<uint8_t> pixel_data`.
  - 불변식(`is_valid()`): `image_size`는 양수여야 하며, `PixelFormat::none`이면 stride=0·버퍼 비어 있음, `PixelFormat::bgr8`이면 `row_stride_bytes >= width * 3`이고 `pixel_data.size() == row_stride_bytes * height`를 강제합니다.
  - 소유권: CPU 픽셀 버퍼는 `Frame`이 직접 소유하며 읽기 전용(`const Frame&`)으로 detector·tracker·sink·observer에 전달됩니다. GPU/zero-copy 메모리는 의도적으로 분리해 추후 별도 계약으로 둡니다.
- **`Detection`**
  - `class_id`(0: AIRPLANE, 1: BIRD, 2: DRONE, 3: HELICOPTER), `confidence`, 원본 픽셀 좌표 `BoundingBox(x, y, width, height)`, `class_name`.
- **`Track`**
  - `TrackId id`(1부터 단조 증가), `BoundingBox bounds`, `TrackState state`(`tentative`, `confirmed`, `lost`, `removed`), `age_frames`, `missed_frames`.
- **`FrameMetrics`**
  - `frame_id`, `captured_at`, `detection_count`, `track_count`, `processing_time`, `detection_time`, `tracking_time`(모두 마이크로초).

---

## 4. 단계별 핵심 로직 상세

### 4.1 데이터셋 파싱·분할·변환 로직 (`scripts/`)

1. **MCOS `.mat` 파싱 (`mcos_parser.py`)**: MATLAB v5 포맷의 MCOS `groundTruth` 객체를 외부 라이브러리 없이 디코딩합니다. 한 프레임에 동일 클래스 객체가 $N$개일 때 MATLAB이 열 우선(column-major: $x_1..x_N, y_1..y_N, w_1..w_N, h_1..h_N$)으로 저장하는 레이아웃을 정확히 복원합니다.
2. **시퀀스 단위 계층화 분할 (`convert_dataset.py`)**: 데이터 누수 방지를 위해 프레임이 아니라 **영상 시퀀스 단위**로 센서(`V`/`IR`)·클래스·거리 구간(`CLOSE`/`MEDIUM`/`DISTANT`)을 계층화해 `70/15/15`(RGB 285개 기준 train 198 / val 45 / test 42)로 나눕니다. 다중 드론 시퀀스는 test에 배치합니다.
3. **전역 고유 파생 Track ID**: 원본 `.mat`에 객체 ID가 없으므로 변환기가 직전 프레임의 **동일 클래스** 박스 간 탐욕적 IoU($> 0.05$)로 연결하되, `track_id` 번호 자체는 시퀀스 전체에서 전역 고유하게 할당합니다(혼합 클래스 프레임에서 ID 충돌 방지, 라벨 공백 후 재등장 시 신규 ID 부여).
4. **COCO 변환 (`export_coco.py`)**: 0-based 프로젝트 클래스를 COCO 관례인 1-based(`1..4`)로 매핑(`project_class_id` 보존)하고, staging 디렉터리에서 검증을 마친 뒤 원자적으로 게시합니다.

### 4.2 YOLOX-s 전처리 (`src/detection/yolox_preprocessor.cpp`)

pinned YOLOX 0.3.0 validation transform과 일치하도록 순수 C++로 구현했습니다.

1. 비율 계산: `scale = min(input_w / src_w, input_h / src_h)` (`640×512` → `scale = 1.0`, `resized = 640×512`).
2. `input_w × input_h × 3` float 텐서를 padding 값 **`114.0F`**로 초기화합니다.
3. `resized_w × resized_h` 영역을 **top-left `(0, 0)`**에 배치하며(중앙 정렬 padding offset 없음), OpenCV `INTER_LINEAR`와 동일한 half-pixel center 좌표 `(out + 0.5) * (src / resized) - 0.5` 기반 bilinear 보간 후 `std::round(clamp(v, 0, 255))`를 적용합니다.
4. 채널 순서는 **BGR 그대로**, 0~1 정규화 없이 **CHW `[1, 3, 640, 640]`** float32 텐서를 생성합니다.

### 4.3 ONNX Runtime 추론 (`src/detection/onnx_yolox_detector.cpp`)

- `UAV_ENABLE_ONNXRUNTIME=ON`일 때 ONNX Runtime 1.23.2 CPU Execution Provider로 세션을 생성합니다.
- 세션 생성 시 입력/출력 개수(각 1개), float32 타입, 정적 입력 shape `[1, 3, input_h, input_w]`, 정적 출력 shape `[1, total_anchors, 5 + num_classes]`(640 4클래스 기준 `[1, 8400, 9]`)를 엄격히 검증합니다.
- `UAV_ENABLE_ONNXRUNTIME=OFF` 기본 빌드에서는 `detect()` 호출 시 필요한 CMake 옵션을 명시한 `std::runtime_error`를 반환합니다.

### 4.4 YOLOX 후처리 (`src/detection/yolox_postprocessor.cpp`)

export된 YOLOX 모델(`decode_in_inference=false`)의 raw tensor `[8400, 9]`를 `Detection[]`으로 변환합니다.

1. **Grid / Stride Decode**: stride $s \in \{8, 16, 32\}$ 순서(각 $80\times 80$, $40\times 40$, $20\times 20$ 그리드)로 각 anchor $(g_x, g_y)$를 복원합니다:
   - $c_x = (\text{raw}_x + g_x) \cdot s$, $\;c_y = (\text{raw}_y + g_y) \cdot s$
   - $w = \exp(\text{raw}_{\log w}) \cdot s$, $\;h = \exp(\text{raw}_{\log h}) \cdot s$
   - $\text{score} = \text{objectness} \times \max_c P(\text{class}_c)$
   - NaN/Inf, `[0, 1]` 범위 밖 확률, `exp` 오버플로는 즉시 예외로 거부합니다.
2. **NMS**: `score >= confidence_threshold` 후보를 confidence 내림차순(동률 시 anchor 순서)으로 결정적 정렬한 뒤 **model 좌표**에서 NMS를 수행합니다(`IoU > nms_threshold` 억제). `class_agnostic_nms=true`(공식 demo 기본)와 `false`(class-aware) 모두 설정 가능합니다.
3. **원본 좌표 복원 및 클리핑**: 선택된 박스의 네 좌표를 `scale`로 나누어 원본 해상도로 복원하고 `[0, orig_w] × [0, orig_h]`로 클리핑합니다. 클리핑 후 면적이 0이면 제외합니다.

### 4.5 2D 등속 Kalman Filter + IoU 추적 (`src/tracking/kalman_iou_tracker.cpp`)

1. **상태 벡터 및 공분산 (`KalmanBoxFilter`)**:
   - 상태: $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y]^T \in \mathbb{R}^6$, 관측: $\mathbf{z} = [c_x, c_y, w, h]^T$.
   - 초기 공분산: 위치/크기 분산 `10.0`, 초기 속도 분산 `1.0e6`(첫 몇 프레임에서 관측으로 속도를 빠르게 수렴).
   - **예측 (`predict`)**: 프레임 타임스탬프 차분 $\Delta t > 0$(동일/첫 프레임은 `default_dt_seconds`)에 대해 $c_x \leftarrow c_x + v_x \Delta t$, $c_y \leftarrow c_y + v_y \Delta t$ 및 $(c_x, v_x)$, $(c_y, v_y)$ 결합 2×2 공분산 + 프로세스 노이즈 $Q$ 갱신.
   - **보정 (`update`)**: $x, y$ 축 각각의 2차원 칼만 이득으로 위치·속도를 함께 보정하고, $w, h$는 독립 스칼라 칼만 이득으로 보정합니다.
2. **연관 및 수명주기 (`KalmanIoUTracker`)**:
   - 모든 활성 트랙에 `predict(dt)`를 적용한 뒤, 예측 박스와 현재 프레임 유효 검출 박스 간 IoU 쌍을 내림차순 정렬해 탐욕적 1:1 매칭(`iou >= iou_threshold`)을 수행합니다.
   - 매칭된 트랙: `KalmanBoxFilter::update` 호출, `hits++`, `missed_frames = 0`. `hits >= min_hits_to_confirm`이면 `confirmed` 전이.
   - 미매칭 트랙: `missed_frames++`. `missed_frames > max_missed_frames`이거나 미확정(`tentative`) 트랙이 기준을 초과하면 `removed` 처리 후 활성 목록에서 제거, 유지 중인 `confirmed` 트랙은 `lost`로 표시하며 등속 예측 위치를 유지합니다.
   - 미매칭 검출: `next_track_id_++`로 신규 `tentative` 트랙 생성.

### 4.6 파이프라인 오케스트레이션 및 측정 경계 (`src/core/pipeline.cpp`)

`TrackingPipeline::run(RunOptions)`는 프레임마다 다음 순서를 강제합니다.

1. `source_.next()` → `frame->is_valid()` 검사 → `frame->captured_at >= last_timestamp_` 단조 증가 검사.
2. `t0 = steady_clock::now()` → `detector_.detect(*frame)` → `t1` → `tracker_.update(*frame, detections)` → `t2`.
3. `FrameMetrics` 생성: `detection_time = t1 - t0`, `tracking_time = t2 - t1`, `processing_time = t2 - t0`.
4. 순서대로 호출: `track_sink_->write(*frame, tracks)` → `metrics_sink_.write(metrics)` → `observer_->on_frame(*frame, detections, tracks, metrics)`.
   - 파일 기록·CSV 출력·오버레이 렌더링·비디오 인코딩 시간은 `FrameMetrics::processing_time`에 **포함되지 않습니다**.

### 4.7 출력·시각화·텔레메트리 안전 규칙

모든 파일 출력기(`MotTrackWriter`, `OpenCvVideoVisualizer`, `CsvMetricsWriter`)는 공통 안전 원칙을 따릅니다.

- **덮어쓰기 금지**: 출력 파일이 이미 존재하면 실패.
- **부모 디렉터리 미자동 생성**: 존재하지 않는 디렉터리는 조용히 만들지 않고 오류 반환.
- **경로 충돌 차단**: 입력 영상, MOT 시퀀스(`seqinfo.ini`, `gt/gt.txt`), 다른 출력 경로(`--output-tracks`, `--output-video`, `--output-metrics`) 간 충돌을 실행 전 정규화 경로 비교로 거부.
- **로캘 고정**: 모든 숫자 출력은 `std::locale::classic()`으로 고정.
- **오버레이 (`overlay.cpp`, `opencv_video_visualizer.cpp`)**: 원본 `const Frame&`를 변경하지 않고 복사본에 검출(청록 1px), 활성 트랙(`confirmed` 녹색 / `tentative` 노랑 / `lost` 주황-빨강 2px, `removed` 생략), HUD(`Frame | t | Det | Trk | Proc`)를 그려 `.avi(MJPG)` 또는 `.mp4(mp4v)`로 저장합니다.
- **지연 통계 (`metrics_logger.cpp`)**: 7열 CSV(`frame_id,captured_at_us,detection_count,track_count,detection_us,tracking_us,processing_us`)를 기록하고 nearest-rank 백분위(`min/mean/p50/p95/p99/max`)를 집계합니다.

### 4.8 오프라인 정량 평가 (`scripts/evaluate_tracking.py`, `scripts/run_e2e_eval.py`)

- **TrackEval 1.3.0 (MIT)**: HOTA(`HOTA/DetA/AssA/LocA`), CLEAR(`MOTA/MOTP/Recall/Precision/TP/FN/FP/IDSW/Frag/MT/PT/ML`), Identity(`IDF1/IDP/IDR/IDTP/IDFP/IDFN`) 계산.
- **범위 분리**: `--mode replay-mot`는 `tracking_only_from_ground_truth_detections`, `--mode video-inference`는 `end_to_end_video_detector_and_tracker`로 `evaluation_scope`를 강제 표기해 GT 리플레이 진단과 실제 모델 성능을 혼동하지 않도록 합니다.
- **다중 시퀀스 집계**: 전체 카운트 합산 기반 `micro_pooled`(CLEAR/Identity)와 시퀀스 단순 평균 `macro_mean`을 함께 `summary.json`에 기록하며, `max_frames` 제한으로 일부 프레임만 실행된 시퀀스에는 `partial_sequence_warning`을 표시합니다.

---

## 5. 빌드 구성 및 CLI 실행 요약

| CMake 구성 | 핵심 옵션 | 활성 기능 |
|---|---|---|
| **CPU-only 기본 빌드** | `-DUAV_ENABLE_TENSORRT=OFF -DUAV_ENABLE_OPENCV=OFF -DUAV_ENABLE_ONNXRUNTIME=OFF` | 코어 라이브러리, `KalmanIoUTracker`, `--replay-mot`, `--output-tracks`, `--output-metrics`, 단위 테스트 21종 |
| **Windows Reference 빌드** | `-DUAV_ENABLE_OPENCV=ON -DUAV_ENABLE_ONNXRUNTIME=ON -DOpenCV_DIR=... -DONNXRUNTIME_ROOT=...` | 위 전체 + `OpenCvFrameSource`, `OnnxYoloXDetector`, `OpenCvVideoVisualizer`, 실제 영상 CLI 및 통합 테스트 |
| **향후 Jetson 빌드** | `-DUAV_ENABLE_TENSORRT=ON` *(현재 `CMakeLists.txt`에서 미구현 `FATAL_ERROR`)* | TensorRT C++ `IDetector` 어댑터(Phase 3 구현 예정) |

```text
uav-tracker --help | --version | self-check
uav-tracker --replay-mot <mot-dir> [--output-tracks <txt>] [--output-metrics <csv>]
uav-tracker --config <yaml> --input <video> [--output-tracks <txt>] [--output-video <avi|mp4>] [--output-metrics <csv>] [--stream-mjpeg <port|host:port>]
```

세부 실행 명령과 설정 스키마는 [runtime-config.md](runtime-config.md), [visualization.md](visualization.md), [telemetry-metrics.md](telemetry-metrics.md), [scripts/README.md](../scripts/README.md)를 참고합니다.
