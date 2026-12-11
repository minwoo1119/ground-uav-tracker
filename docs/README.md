# 문서 안내 (`/docs`)

지상 고정 RGB 카메라 기반 소형 UAV 탐지·추적 프로젝트의 설계, 구현 로직, 실험 기록 및 Jetson 배포 로드맵 문서 모음입니다.

## 1. 핵심 종합 문서

| 문서 | 내용 |
|---|---|
| [시스템 종합 개요 및 로직 정리](system-overview.md) | 현재 구현 현황, 전체 아키텍처, 데이터 계약, 전처리·추론·후처리·Kalman+IoU 추적·시각화·텔레메트리·배치 평가 핵심 로직 |
| [Jetson Orin Nano 및 GPU 학습 로드맵](jetson-orin-nano-roadmap.md) | 추후 CUDA GPU 본 학습과 Jetson Orin Nano 단계별(Phase 0~6) 배포·TensorRT·실시간 입력·프로파일링 작업 가이드 |
| [아키텍처 요약](architecture.md) | C++ 런타임 포트/어댑터 경계와 확정/미확정 설계 요약 |
| [의사결정 현황](decisions-pending.md) | 사용자 승인 완료 항목과 미결정(TBD) 항목 관리표 |

## 2. C++ 런타임 세부 계약

| 문서 | 내용 |
|---|---|
| [실제 영상 Runtime 설정](runtime-config.md) | `--config <yaml> --input <video>` 실행법과 strict 2단계 설정 문법 |
| [ONNX Runtime CPU 검출기](onnx-runtime-detector.md) | `Frame` CPU BGR8 계약, 전처리, ONNX Runtime 1.23.2 CPU 빌드/테스트 절차 |
| [YOLOX C++ 후처리 계약](yolox-cpp-postprocessing.md) | `[1, 8400, 9]` stride 8/16/32 decode, letterbox 복원, NMS 계약 |
| [결과 시각화 및 영상 저장](visualization.md) | `IFrameObserver`, 오버레이 색상/HUD 규칙, `--output-video (.avi/.mp4)` 안전 규칙 |
| [프레임별 지연 텔레메트리 로깅](telemetry-metrics.md) | `MetricsAggregator`, 7열 CSV(`--output-metrics`), nearest-rank 백분위(`p50/p95/p99`) |

## 3. 데이터·모델·평가

| 문서 | 내용 |
|---|---|
| [데이터셋 검토 보고서](datasets/DATASET_REVIEW.md) | DroneDetectionThesis RGB/IR 구조 분석, 클래스/크기 분포, 분할 정책 |
| [검출 모델 후보 및 Jetson 배포 전략](detector-model-strategy.md) | YOLOX-s / RT-DETRv2-S / Ultralytics YOLO 라이선스 및 배포 경로 비교 |
| [YOLOX-s 640 Windows Baseline](yolox-windows-baseline.md) | Python 3.12 환경, 285개 RGB 다운로드, COCO 변환, 학습/평가/ONNX export 절차 |
| [실험 기록](experiments.md) | GT replay 기준선, CPU/ONNX/CLI 구조 검증 기록 및 향후 실험 양식 |
| [오프라인 파이썬 도구 가이드](../scripts/README.md) | MCOS 파서, 변환기, TrackEval 단일/배치 평가 러너(`run_e2e_eval.py`) CLI 안내 |
| [데이터 저장 정책](../data/README.md) | 원본 데이터 출처 및 Git 제외 규칙 |

## 4. 개발 워크플로

| 문서 | 내용 |
|---|---|
| [AI Agent 작업 절차](AGENT_WORKFLOW.md) | Issue 생성 → 전용 브랜치 → 구현·검증 → 한글 커밋 → Draft PR 필수 절차 |
| [사람 중심 개발·리뷰 원칙](DEVELOPMENT_WORKFLOW.md) | 코드 이해 확인 및 PR 리뷰 기준 |
