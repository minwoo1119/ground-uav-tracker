# 실험 기록

아래 양식은 모델과 평가 기준을 결정한 뒤 사용합니다. 현재 기록된 수치는 GT detection replay 기반 tracker 진단이며 실제 검출 모델 성능이 아닙니다.

## 실험 정보

- 실험 ID:
- 날짜:
- 목적:
- 코드 리비전:
- 장비/소프트웨어 환경:
- 데이터셋 및 분할:
- 모델/추적 구성:
- 추적 결과 파일(MOTChallenge, 선택):

## 측정 항목

- 검출 정확도:
- 소형 객체 recall:
- 새/기타 객체 오탐:
- tracking success:
- FPS:
- latency:

## 결과 및 관찰

- 결과:
- 제한 사항:
- 후속 실험:

## 추적 결과 파일 주의사항

`--output-tracks <path>`로 생성한 파일은 재현 가능한 후속 평가 입력이며, 파일 생성 자체가 추적 성능 검증을 의미하지 않습니다. 현재 writer는 confidence와 3D 좌표를 `-1`로 기록하고 공식 MOTA/IDF1을 계산하지 않습니다. 평가 도구, 매칭 기준 및 합격 기준이 결정되기 전에는 이 파일로 성능을 주장하지 않습니다.

## TrackEval 기록 항목

- 평가 도구 및 버전: `trackeval==1.3.0`
- 평가 범위: GT detection replay 기반 tracking-only
- CLEAR/Identity IoU threshold: 기본 `0.5` 또는 실행값
- HOTA / DetA / AssA / LocA:
- MOTA / MOTP / IDSW / Frag:
- IDF1 / IDP / IDR:
- GT ID 출처: 원본 제공 / 변환기 파생(현재 데이터셋은 파생)

원본 라벨에 객체 ID가 없으므로 현재 MOT GT의 ID 기반 지표는 변환기의 IoU 연결 결과에 영향을 받습니다. 합격 기준은 여전히 TBD이며, 실제 검출 모델을 연결하기 전 결과는 end-to-end 탐지·추적 성능이 아닙니다.

## 2026-11-07 Tracking-only 샘플 기준선

- 목적: `KalmanIoUTracker`의 GT detection replay 결과와 TrackEval 어댑터 연결 검증
- 환경: Windows 11, MSVC Release, `trackeval==1.3.0`, Python 3.12
- 데이터: 로컬 변환 샘플(Git 제외), 결과 파일도 커밋하지 않음
- CLEAR/Identity IoU threshold: `0.5`
- HOTA: TrackEval alpha `0.05..0.95` 평균
- 합격 기준: 없음(TBD)

| 시퀀스 | GT boxes | Tracker rows | HOTA | MOTA | IDF1 | IDSW | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `V_DRONE_001` | 301 | 301 | 0.9780 | 1.0000 | 1.0000 | 0 | 0 | 0 |
| `V_AIRPLANE_007` | 300 | 305 | 0.7963 | 0.9800 | 0.8430 | 1 | 0 | 5 |
| `V_BIRD_009` | 1229 | 1254 | 0.9793 | 0.9797 | 0.9899 | 0 | 0 | 25 |
| `V_DRONE_108` | 520 | 525 | 0.9869 | 0.9904 | 0.9952 | 0 | 0 | 5 |
| `V_HELICOPTER_040` | 851 | 856 | 0.9942 | 0.9941 | 0.9971 | 0 | 0 | 5 |
| `IR_BIRD_001` | 384 | 394 | 0.7587 | 0.9714 | 0.7481 | 1 | 0 | 10 |

해석 제한: tracker는 실제 detector 출력이 아니라 GT box를 입력받았습니다. GT ID도 원본 제공값이 아니라 변환기의 탐욕적 IoU 연결로 파생됐습니다. 따라서 이 표는 평가 파이프라인과 연관 로직의 회귀 기준선이며 모델 정확도나 배포 성능 비교표가 아닙니다.

## 2026-11-12 YOLOX-s CPU·ONNX 구조 검증

- 목적: 승인된 4클래스 YOLOX-s 640 baseline의 데이터·가중치·export 경로 검증
- 환경: Windows, Python 3.12.15, PyTorch 2.9.1+cpu, CUDA 없음
- 데이터: RGB 285개, 이미지 89,233장, annotation 96,245개
- 사전학습 가중치: 공식 `yolox_s.pth`의 호환 계층 로드(80클래스 분류 head 제외)
- CPU smoke: 64×64 forward/backward 1회 통과, 구조 검증용 미학습 checkpoint
- ONNX: opset 18, 입력 `[1,3,640,640]`, 출력 `[1,8400,9]`, ONNX checker 및 Runtime CPU 추론 통과
- 성능 수치: 기록하지 않음. CUDA 전체 학습과 AP/Recall 평가는 미실행

## 2026-11-16 C++ ONNX Runtime CPU 경로 검증

- 목적: Frame pixel → YOLOX 전처리 → ONNX Runtime → C++ 후처리 연결 검증
- 환경: Windows, MSVC Release, ONNX Runtime CPU 1.23.2, OpenCV 4.11.0
- model: `untrained_cpu_smoke_checkpoint`에서 export한 local ONNX(Git 제외)
- synthetic BGR8 frame: inference 및 `[1,8400,9]` output 계약 통과
- 실제 영상: `V_DRONE_001.mp4` 첫 frame의 OpenCV decode, owned BGR8 copy 및 inference 통과
- 결과: 두 입력 모두 confidence 0.99에서 detection 0개
- 해석 제한: 미학습 smoke model의 0 detection은 정확도 결과가 아니며, 경로와 shape 검증만 의미함
- 미검증: 학습 checkpoint AP/Recall, CPU latency/FPS, CUDA/TensorRT/Jetson

## 2026-11-17 실제 영상 CLI 구조 검증

- 목적: runtime config → OpenCV 영상 → ONNX Runtime detector → Kalman+IoU tracker → 선택적 MOT writer 연결 검증
- 환경: Windows, MSVC Release, ONNX Runtime CPU 1.23.2, OpenCV 4.11.0
- 입력: local 미학습 smoke ONNX와 `V_DRONE_001.mp4` 첫 frame(`max_frames: 1`)
- 결과: frame 1개 처리, detection 0개, track 0개, 빈 MOT 결과 파일 생성
- 자동 검증: ONNX/OpenCV 활성 CTest에서 core unit, CLI video, detector integration 3개 통과
- 해석 제한: 0 detection은 미학습 model 결과이며 정확도 실패/성공을 의미하지 않음. 단일 frame 처리 시간은 FPS 또는 latency 기준으로 기록하지 않음
- 미검증: 학습 checkpoint end-to-end 결과, 전체 영상 평가, 화면 시각화, camera/RTSP, TensorRT/Jetson

## 배치 평가 자동화 (`scripts/run_e2e_eval.py`)

다중 시퀀스 또는 `splits/test_videos.txt` 기준 비교 실험은 `scripts/run_e2e_eval.py`를 통해 C++ `uav-tracker` 실행, TrackEval(시퀀스별·micro-pooled·macro-mean) 지표 계산, 프레임별 지연 CSV(`detection_us`/`tracking_us`/`processing_us` nearest-rank 백분위) 집계를 `<output-dir>/summary.json`에 일괄 기록합니다.

- `replay-mot` 모드: GT detection 리플레이 기반 tracking-only 진단(검출 성능 아님)
- `video-inference` 모드: 실제 영상 ONNX 검출 + 추적 종단 평가(단, 미학습 smoke 모델 결과나 `max_frames` 제한 실행 결과는 정확도/실시간 성능 기준으로 기록하지 않음)
- 결과 디렉터리(`evaluation/results/` 등)와 생성 영상·CSV는 Git 제외 대상입니다.
