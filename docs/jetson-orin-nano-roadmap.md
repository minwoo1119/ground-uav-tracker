# 추후 작업 로드맵: CUDA GPU 학습 및 Jetson Orin Nano 배포

이 문서는 Windows CPU 개발 환경에서 소프트웨어 파이프라인 구현(PR #32)을 마친 뒤, **별도 CUDA GPU 환경**과 **NVIDIA Jetson Orin Nano 실장비**에서 수행해야 할 작업을 단계별로 정리한 실행 가이드입니다.

> **원칙**
> - JetPack, CUDA, TensorRT, OpenCV, GStreamer의 구체적 버전은 **실제 Jetson 장비에서 확인하기 전까지 고정하지 않습니다**(TBD 유지).
> - 측정되지 않은 FPS, 지연시간, 정확도, 전력 수치를 목표치나 완료 결과로 미리 기재하지 않습니다.
> - 각 단계는 `docs/AGENT_WORKFLOW.md`에 따라 **독립된 GitHub Issue → 전용 브랜치 → 실측 검증 → Draft PR** 단위로 진행합니다.

---

## 1. 역할 분리: 왜 ‘학습(GPU)’과 ‘배포(Jetson)’를 나누는가

```text
[트랙 A: 별도 NVIDIA CUDA GPU 환경] (데스크톱 GPU / Colab / 클라우드)
  COCO dataset (89,233 frames, 4 classes)
    -> scripts/train_yolox.py (YOLOX-s 640 full-frame)
    -> scripts/evaluate_yolox.py (val/test COCO AP, Small Recall, Drone/Bird 오탐)
    -> scripts/export_yolox_onnx.py -> yolox_s_uav.onnx (교환 산출물)

                          |  ONNX 파일 전달 (TensorRT engine은 복사하지 않음)
                          v

[트랙 B: NVIDIA Jetson Orin Nano (Linux / aarch64)]
  yolox_s_uav.onnx (또는 구조/속도 검증 단계에서는 yolox_smoke.onnx)
    -> 대상 Jetson에서 직접 TensorRT FP16 engine 빌드 (.engine)
    -> C++ TensorRtYoloXDetector (UAV_ENABLE_TENSORRT=ON)
    -> 기존 YoloXPostprocessor -> KalmanIoUTracker -> MotTrackWriter / CsvMetricsWriter / Visualizer
    -> 실시간 카메라/RTSP 입력 + tegrastats 프로파일링 + run_e2e_eval.py 종단 평가
```

- **Jetson에서 전체 학습을 하지 않는 이유**: 89,233프레임 50 epoch 학습은 Jetson Orin Nano의 메모리·전력·발열 제약상 비효율적입니다.
- **TensorRT engine을 대상 Jetson에서 직접 빌드하는 이유**: TensorRT engine은 대상 GPU 아키텍처, TensorRT 버전, 플랫폼에 종속되므로 다른 PC에서 만든 `.engine`을 복사하지 않고 `.onnx`를 전달해 Jetson에서 생성합니다.
- **병행 가능성**: 학습 완료된 `yolox_s_uav.onnx`가 아직 없더라도, 기존 미학습 `yolox_smoke.onnx`를 사용해 **Jetson Phase 0~3(환경 확인, aarch64 빌드, TensorRT engine 변환 및 추론 지연 측정)**을 먼저 진행하고 나중에 학습된 `.onnx`만 교체할 수 있습니다.

---

## 2. 선행/병행 트랙: CUDA GPU에서 YOLOX-s 본 학습 및 모델 확보

상세 명령은 [yolox-windows-baseline.md](yolox-windows-baseline.md)에 이미 준비되어 있습니다.

1. **환경 구성**: Python 3.12 + `requirements/pytorch-cu128.txt`(또는 호스트 드라이버에 맞는 공식 CUDA PyTorch) + `requirements/training-yolox.txt` + `requirements/yolox-source.txt` (`torch.cuda.is_available() == True` 확인).
2. **본 학습 실행 (`scripts/train_yolox.py`)**: 4클래스(`AIRPLANE/BIRD/DRONE/HELICOPTER`), `640×640` full-frame, 공식 `yolox_s.pth` 초기화, 고정 seed 기록.
3. **Validation 튜닝 & Test 최종 평가 (`scripts/evaluate_yolox.py`)**:
   - `val` split에서 `confidence_threshold`, `nms_threshold`, `class_agnostic_nms` 및 `KalmanIoUTracker` 파라미터 조정(test leakage 방지).
   - `test` split에서 전체 mAP, 클래스별 AP/AR, COCO Small Recall, **Drone vs Bird 혼동 행렬** 측정.
4. **ONNX Export 및 종단 검증**:
   - `scripts/export_yolox_onnx.py`로 `yolox_s_uav.onnx` 생성(`[1,3,640,640] -> [1,8400,9]` 검증).
   - `scripts/run_e2e_eval.py --mode video-inference --split-file data/processed/video_v/splits/test_videos.txt`로 실제 검출 기반 MOTA/HOTA/IDF1 측정 및 `--save-overlay-video` 샘플 육안 검수.
   - 소형 드론 Recall이 부족하면 별도 Experiment Issue로 `1280 full-frame` vs `overlap tiling` 비교([detector-model-strategy.md](detector-model-strategy.md) 5절).

---

## 3. Jetson Orin Nano 단계별 작업 로드맵

### Phase 0. 장비 환경 점검 및 기준선 기록 (코드 변경 없음)

- **목적**: 장비에 실제 설치된 OS/JetPack/라이브러리 버전을 확인해 이후 Issue의 고정 기준으로 삼음.
- **확인 항목**:
  - JetPack / L4T 버전 (`/etc/nv_tegra_release`, `dpkg-query --show nvidia-l4t-core`)
  - CUDA (`nvcc --version`), cuDNN, TensorRT (`dpkg -l | grep tensorrt`, `/usr/src/tensorrt/bin/trtexec --version`)
  - 컴파일러(`g++ --version`), CMake(`cmake --version`), OpenCV(`pkg-config --modversion opencv4`), GStreamer(`gst-inspect-1.0 --version`)
  - 전력 모드 및 메모리(`sudo nvpmodel -q`, `free -h`, `df -h`)
- **산출물**: `docs/decisions-pending.md`의 Jetson 스택 항목 확정 제안 및 사용자 승인.

### Phase 1. Linux / aarch64 C++ 빌드 및 기존 테스트 이식 검증

- **목적**: 현재 C++20 코드가 Windows/MSVC뿐 아니라 Jetson의 Linux/GCC(aarch64)에서도 경고·오류 없이 빌드되고 테스트를 통과하는지 확인.
- **작업 내용**:
  - `cmake -S . -B build-jetson-cpu -DUAV_ENABLE_TENSORRT=OFF -DUAV_ENABLE_OPENCV=ON -DUAV_ENABLE_ONNXRUNTIME=OFF -DUAV_BUILD_TESTS=ON`
  - GCC 엄격 경고(`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion`)에서 발생하는 이식성 이슈 수정(예: `size_t`/`int` 부호 변환, 파일시스템 경로 대소문자).
  - CTest `uav_tests` 21/21 통과, `--replay-mot` + `--output-metrics` 실행, OpenCV `VideoCapture`/`VideoWriter` 동작(FFmpeg/GStreamer 백엔드) 확인.

### Phase 2. ONNX → TensorRT Engine 변환 및 수치 정합성 검증

- **목적**: C++ 어댑터를 작성하기 전에 `trtexec`로 ONNX 그래프가 대상 Jetson의 TensorRT에서 문제없이 변환되고 출력 텐서가 일치하는지 선행 확인.
- **작업 내용**:
  - `trtexec --onnx=yolox_s_uav.onnx --saveEngine=yolox_s_uav_fp16.engine --fp16` 실행(정적 `[1,3,640,640]`, batch 1).
  - `--fp32` 대비 `--fp16` 출력 텐서(`[1,8400,9]`) 최대/평균 절대 오차 및 `YoloXPostprocessor` 통과 후 박스 일치 여부 검증.
  - `trtexec`의 순수 GPU 추론 latency baseline 기록(아직 end-to-end FPS로 해석하지 않음).
  - *(선택)* INT8 양자화가 필요하면 별도 calibration 데이터셋(train/val 일부, test 제외) 및 정확도 손실 비교 실험을 사용자 승인 후 진행.

### Phase 3. `TensorRtYoloXDetector` 구현 및 `UAV_ENABLE_TENSORRT=ON` 연결

- **목적**: 기존 `IDetector` 포트 뒤에 TensorRT C++ 추론 어댑터를 구현하여 ONNX Runtime CPU 어댑터를 대체·병행 가능하게 함.
- **재사용할 기존 모듈** (변경 최소화):
  - `preprocess_yolox_bgr` (1차 구현 시 CPU 전처리 재사용 → 이후 Phase 5에서 병목 확인 시 CUDA 전처리로 교체)
  - `YoloXPostprocessor` (raw `[1,8400,9]` → `Detection[]` 완전 재사용)
  - `KalmanIoUTracker`, `TrackingPipeline`, `MotTrackWriter`, `CsvMetricsWriter`, `OpenCvVideoVisualizer`
- **신규/수정 범위**:
  - `CMakeLists.txt`: `UAV_ENABLE_TENSORRT=ON`의 `FATAL_ERROR` 가드를 실제 TensorRT(`nvinfer`, `cudart`) 탐색·링크로 교체(`UAV_HAS_TENSORRT=1/0`).
  - `include/uav/detection/tensorrt_yolox_detector.hpp`, `src/detection/tensorrt_yolox_detector.cpp`:
    - `nvinfer1::IRuntime`, `ICudaEngine`, `IExecutionContext`, CUDA device buffer, `cudaStream_t`를 RAII 스마트 포인터로 관리.
    - 로드 시 바인딩 이름/개수/dtype/정적 shape(`[1,3,640,640]`, `[1,8400,9]`) 검증.
    - `detect(const Frame&)`: 전처리 → `cudaMemcpyAsync(H2D)` → `enqueueV3`(TensorRT 버전별 API 확인) → `cudaMemcpyAsync(D2H)` → `cudaStreamSynchronize` → `YoloXPostprocessor`.
  - `include/uav/core/runtime_config.hpp`, `src/core/runtime_config.cpp`, `apps/uav_tracker_main.cpp`:
    - `detection.backend` (`onnxruntime` | `tensorrt`) 등 실행 백엔드 선택 계약 추가(사용자 승인 후 스키마 확정).
  - 통합 테스트: Jetson에서 합성 프레임 + 실제 `V_DRONE_001.mp4`로 `uav_tensorrt_tests` 및 `uav-tracker --config ... --input ... --output-metrics ...` 검증.

### Phase 4. 실시간 영상 입력 확장 (카메라 / RTSP / GStreamer)

- **목적**: 로컬 `.mp4` 파일 외에 지상 고정 RGB 카메라(USB/CSI) 또는 IP 카메라(RTSP)에서 실시간 프레임을 획득.
- **작업 내용**:
  - 카메라 모델, 해상도, FPS, 인터페이스(USB V4L2 / CSI Argus / RTSP) 사용자 확정.
  - `IFrameSource` 신규 구현체(예: `GStreamerFrameSource` 또는 확장된 `OpenCvFrameSource` GStreamer 파이프라인) 추가.
  - 단조 증가 `Timestamp` 생성(시스템 monotonic clock 또는 캡처 타임스탬프 기준), 스트림 끊김/재연결·프레임 드롭 오류 정책 및 안전한 종료(SIGINT) 처리 구현.

### Phase 5. 실장비 성능 프로파일링 및 측정 근거 기반 최적화

`README.md` 11.2절 원칙에 따라 **측정 결과를 근거로 필요한 최적화만 순차 적용**합니다.

1. **기본 실측 수집**:
   - `--output-metrics` CSV로 `detection_us`, `tracking_us`, `processing_us` (`p50/p95/p99/max`) 측정.
   - 디코딩~출력 전체 구간을 포함한 End-to-End Latency 및 Processed FPS 별도 계측.
   - `tegrastats`로 CPU/GPU 사용률, RAM, 전력(W), 온도(°C)를 전력 모드(`nvpmodel`) 조건과 함께 기록.
2. **병목에 따른 선택적 최적화 후보**:
   - **전처리 CPU 병목이 큰 경우**: `preprocess_yolox_bgr`의 letterbox/bilinear/CHW 변환을 CUDA 커널(또는 NPP)로 이전하고, H2D 복사 및 GPU-resident `Frame` 계약(zero-copy / pinned memory) 별도 도입.
   - **디코딩·인코딩이 추론을 블로킹하는 경우**: NVDEC/NVENC(GStreamer `nvv4l2decoder`/`nvv4l2h264enc`) 연동 및 Producer-Consumer 비동기 큐(드롭 최신/오래된 프레임 정책 명시).
   - **추론 예산이 부족한 경우**: 추론 주기(예: 매 $N$프레임 검출 + 중간 프레임 Kalman 예측) 비교 실험.
   - **실시간 화면 모니터링이 필요한 경우**: 모니터 연결 환경용 선택적 `--show` GUI 또는 경량 네트워크 스트리밍 검토.

### Phase 6. 종단 정량 평가 및 포트폴리오 최종 정리

- 학습 완료 ONNX → Jetson FP16 TensorRT engine 기준으로 `scripts/run_e2e_eval.py`를 실행해 `test_videos.txt` 42시퀀스의 HOTA/MOTA/IDF1 + Jetson 지연 분포를 확보.
- `docs/experiments.md`에 **PC CPU ONNX vs PC CUDA vs Jetson Orin Nano TensorRT FP16** 비교표(동일 데이터 분할·동일 모델·측정 조건 명시) 기록.
- `docs/decisions-pending.md`와 `README.md`의 미확정/미검증 항목 갱신 및 프로젝트 자체 `LICENSE` 결정.

---

## 4. Jetson 단계 진행 시 사용자 승인이 필요한 결정 목록

`AGENTS.md` 4절에 따라 아래 항목은 구현 전에 사용자에게 근거·대안을 제시하고 승인을 받습니다.

- [ ] **Jetson 소프트웨어 스택 고정 버전**: 실제 장비에서 확인한 JetPack / CUDA / TensorRT / OpenCV / GStreamer 버전
- [ ] **TensorRT 정밀도 정책**: FP16 기본 vs INT8 양자화(calibration 포함 여부)
- [ ] **실시간 입력 사양**: 카메라 모델, 화각, 해상도, 입력 방식(USB / CSI / RTSP)
- [ ] **프레임 처리·추론 전략**: `640` 유지 vs `1280` vs `overlap tiling`, 매 프레임 추론 vs 추론 주기 조정, 동기 vs 비동기 큐
- [ ] **합격 기준 및 운영 정책**: 목표 FPS / End-to-End Latency / 최소 Recall·MOTA 기준, 로그 보존 정책
- [ ] **저장소 자체 `LICENSE`**: 공개 포트폴리오 라이선스 선택(예: MIT / Apache-2.0 등)
