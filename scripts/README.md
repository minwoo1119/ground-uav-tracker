# 오프라인 데이터셋 전처리 및 변환 도구

이 디렉터리는 DroneDetectionThesis(Halmstad University) 등 항공체 관측 데이터셋의 MATLAB `.mat` 라벨을 디코딩하고, 4클래스 기준 마스터 JSON 및 파생 어노테이션(YOLO, MOT Challenge, 데이터 분할, 크기 분포 통계)으로 변환하는 오프라인 파이썬 도구를 제공합니다.

> [!NOTE]
> **데이터 변환 도구는 외부 의존성 제로(Zero Dependencies)**
> MCOS 파싱과 데이터 변환 도구는 파이썬 표준 라이브러리만 사용합니다. `evaluate_tracking.py`만 표준 MOT 지표 계산을 위해 별도 가상환경의 TrackEval/NumPy/SciPy를 사용합니다.

---

## 1. 지원 클래스 구성 (4-Class Mapping)

사용자 합의에 따라 지상 대공 관측의 4대 비행체 클래스를 지원합니다.

| Class ID | Class Name | 비고 |
|---|---|---|
| `0` | **AIRPLANE** | 고정익 항공기 |
| `1` | **BIRD** | 조류 (드론 오탐 방지용) |
| `2` | **DRONE** | 소형 무인기 / 쿼드콥터 |
| `3` | **HELICOPTER** | 회전익 헬리콥터 |

---

## 2. 제공 스크립트 목록

| 파일 | 주요 역할 |
|---|---|
| `mcos_parser.py` | MATLAB v5 `.mat` 내부 MCOS `groundTruth` 객체를 파싱하여 5열 타임테이블 스트라이드와 가변 BBox `(N x 4)`를 디코딩 |
| `metadata_parser.py` | `Video_dataset_description.xlsx`를 순수 파이썬으로 파싱하여 시퀀스별 메타데이터(거리 Bin, 기종, 촬영 출처) 추출 |
| `convert_dataset.py` | 마스터 JSON 중간 표현 생성, YOLO txt 변환, MOT Challenge 변환, 센서별 계층화 Train/Val/Test 분할, 데이터셋 통계(`analyze`) 생성 파이프라인 |
| `video_probe.py` | 디코딩 없이 `.mp4` 헤더에서 코덱·해상도·프레임 수·FPS를 읽는 도구 |
| `test_converter.py` | 모의 MAT5/MP4 버퍼 기반 단위 테스트 + 실제 라벨 파일 회귀 테스트(선택) |
| `evaluate_tracking.py` | MOT GT와 C++ tracker 결과를 TrackEval HOTA/CLEAR/Identity 지표로 비교 |
| `test_tracking_evaluation.py` | 완전 일치, 누락, ID switch, 잘못된 MOT 행에 대한 평가 어댑터 테스트 |
| `run_e2e_eval.py` | 다중 시퀀스(`--sequences` 또는 `--split-file`)에 대해 C++ `uav-tracker` 실행 → TrackEval 집계 + 지연 CSV 통계를 `summary.json`으로 통합 |
| `test_e2e_eval.py` | 배치 평가 러너의 split 파싱, CSV 지연 통계, micro/macro 집계, stub CLI 및 오류 경로 테스트 |
| `download_rgb_videos.py` | 고정된 공식 commit에서 RGB MP4 285개를 받아 크기와 Git blob SHA-1 검증 |
| `export_coco.py` | 마스터 JSON·split·실제 MP4를 검증하고 YOLOX용 COCO 이미지/annotation 생성 |
| `train_yolox.py` | CUDA Windows 호스트에서 4클래스 YOLOX-s 학습 실행 |
| `evaluate_yolox.py` | 학습 checkpoint를 val/test COCO AP·클래스별 AP/AR로 평가 |
| `yolox_smoke.py` | CPU에서 모델·사전학습 가중치 호환성과 forward/backward 한 단계 검증 |
| `export_yolox_onnx.py` | checkpoint를 정적 640 ONNX로 변환하고 checker·ONNX Runtime 검증 |

---

## 3. 사용 방법 (CLI Guide)

### 3.1 단위 테스트 실행

```sh
python scripts/test_converter.py -v

# 원본 *_LABELS.mat가 있는 로컬 폴더로 실제 파일 회귀 테스트까지 실행
UAV_DATASET_LABELS_DIR=data/raw/Video_V python scripts/test_converter.py -v
```

환경 변수가 없거나 해당 파일이 없으면 실제 파일 테스트는 skip된다. 검증 환경은 Python 3.14(`uv run python`)이며 다른 버전은 미확인이다.

YOLOX baseline의 Python 3.12 환경 구성, 전체 데이터 변환, 학습 및 ONNX 명령은 [YOLOX-s 640 Windows baseline](../docs/yolox-windows-baseline.md)을 참고합니다. COCO exporter와 다운로더의 의존성 없는 단위 테스트는 다음과 같이 실행합니다.

```powershell
python -m unittest scripts/test_coco_export.py scripts/test_rgb_download.py -v
```

### 3.2 개별 `.mat` 라벨 파일 검사

단일 MATLAB 라벨 파일의 프레임 수와 클래스별 BBox 개수를 빠르게 확인할 수 있습니다.

```sh
# 요약 출력
python scripts/mcos_parser.py data/raw/Video_V/V_DRONE_001_LABELS.mat

# 전체 JSON 덤프
python scripts/mcos_parser.py data/raw/Video_V/V_DRONE_001_LABELS.mat --json
```

### 3.3 추적 결과 정량 평가

평가 의존성은 데이터 변환 환경과 분리합니다. TrackEval 1.3.0은 MIT 라이선스이며 HOTA, CLEAR(MOTA/MOTP/IDSW/Frag), Identity(IDF1/IDP/IDR) 공식 구현을 제공합니다.

```powershell
uv venv .venv-eval --python 3.12
uv pip install --python .venv-eval\Scripts\python.exe -r requirements\evaluation.txt

.\.venv-eval\Scripts\python.exe scripts\test_tracking_evaluation.py -v

.\.venv-eval\Scripts\python.exe scripts\evaluate_tracking.py `
  --sequence-dir data\processed_sample\mot\V_DRONE_001 `
  --tracks build-evaluation\V_DRONE_001-tracks.txt
```

Linux에서는 `.venv-eval/bin/python`을 사용합니다. 결과는 JSON으로 stdout에 출력되며 입력 파일은 수정하지 않습니다. `--iou-threshold`는 CLEAR와 Identity 매칭에만 적용되고 기본값은 TrackEval 기본값과 같은 `0.5`입니다. HOTA는 자체 임계값 범위 전체를 평가합니다.

> [!WARNING]
> 원본 `.mat` 라벨에는 객체 ID가 없습니다. MOT GT의 ID는 변환기에서 IoU 연결로 파생한 값이므로 IDF1, IDSW, AssA는 **파생 ID 기준 tracking-only 진단값**입니다. 또한 tracker 입력 자체가 GT detection이므로 이 결과를 실제 검출 모델의 end-to-end 성능으로 표현하면 안 됩니다.
>
> 객체 연결 후보는 같은 클래스의 직전 프레임 객체로 제한하지만, `track_id` 자체는 시퀀스 전체에서 고유하게 부여합니다. 따라서 MOT 출력이 클래스 ID를 별도로 보존하지 않아도 서로 다른 클래스가 동일한 `(frame, track_id)`를 만들지 않습니다.

#### 다중 시퀀스 종단 배치 평가 (`run_e2e_eval.py`)

`run_e2e_eval.py`는 C++ `uav-tracker` 실행, TrackEval(시퀀스별·micro-pooled·macro-mean) 평가, `--output-metrics` 7열 CSV 지연 통계 집계를 한 번에 수행해 `<output-dir>/summary.json`과 stdout JSON으로 기록합니다. 기존 결과 보호를 위해 비어 있지 않은 `--output-dir`는 거부합니다.

```powershell
# 1) GT detection replay 기반 tracking-only 배치 평가
.\.venv-eval\Scripts\python.exe scripts\run_e2e_eval.py `
  --mode replay-mot `
  --tracker-bin build-cpu\Release\uav-tracker.exe `
  --mot-root data\processed_sample\mot `
  --output-dir evaluation\results\replay-batch `
  --sequences V_DRONE_001 V_AIRPLANE_007 V_BIRD_009

# 2) 실제 영상 ONNX 검출·추적 배치 평가 (학습된 ONNX 준비 후 test_videos.txt 활용)
.\.venv-eval\Scripts\python.exe scripts\run_e2e_eval.py `
  --mode video-inference `
  --tracker-bin build-onnx\Release\uav-tracker.exe `
  --mot-root data\processed\video_v\mot `
  --videos-dir data\raw\Video_V `
  --config configs\local-runtime.yaml `
  --split-file data\processed\video_v\splits\test_videos.txt `
  --output-dir evaluation\results\e2e-test `
  --extra-path C:\path\to\opencv\build\x64\vc16\bin
```

`--save-overlay-video`를 추가하면 `video-inference` 모드에서 시퀀스별 `overlay.avi`도 함께 저장합니다. `replay-mot` 결과는 `tracking_only_from_ground_truth_detections`, `video-inference` 결과는 `end_to_end_video_detector_and_tracker`로 `evaluation_scope`를 명시해 혼동을 막습니다.

### 3.4 전체 파이프라인 일괄 실행 (`all`)

라벨 디렉터리로부터 마스터 JSON, 계층화 분할, YOLO 라벨, MOT 시퀀스, 통계 리포트를 한 번에 생성합니다.

```sh
python scripts/convert_dataset.py all \
  --labels-dir data/raw/Video_V \
  --metadata-file data/raw/Video_dataset_description.xlsx \
  --videos-dir data/raw/Video_V \
  --sensor V \
  --output-dir data/processed
```

생성되는 디렉터리 구조:
```text
data/processed/
├── dataset_master.json       # 통합 마스터 어노테이션 JSON
├── dataset_stats.json        # 전수 프레임·클래스·크기 분포 통계 JSON
├── splits/
│   ├── splits.json           # 분할 요약 메타데이터
│   ├── train_videos.txt      # 학습용 시퀀스 목록 (70%)
│   ├── val_videos.txt        # 검증용 시퀀스 목록 (15%)
│   └── test_videos.txt       # 평가용 시퀀스 목록 (15%)
├── yolo/
│   ├── data.yaml             # YOLO 학습 설정 파일 (nc: 4, names)
│   └── labels/               # 정규화된 frame별 txt 어노테이션
└── mot/
    └── <시퀀스명>/
        ├── seqinfo.ini       # MOT Challenge 시퀀스 메타데이터
        └── gt/
            └── gt.txt        # <frame>,<id>,<x>,<y>,<w>,<h>,1,-1,-1,-1
```

### 3.5 세부 단계별 실행

#### A. 마스터 JSON 생성 (`build-master`)
```sh
python scripts/convert_dataset.py build-master \
  --labels-dir data/raw/Video_V \
  --metadata-file data/raw/Video_dataset_description.xlsx \
  --output data/processed/dataset_master.json
```

#### B. 계층화 분할 생성 (`generate-splits`)
센서(`V`/`IR`), 클래스 4종, 거리 구간(CLOSE/MEDIUM/DISTANT)을 균등 배분하여 70 : 15 : 15 분할을 생성합니다. `--sensor V` 옵션으로 특정 센서만 필터링할 수 있으며, 다중 드론 영상은 자동으로 test 세트에 배정됩니다.
```sh
python scripts/convert_dataset.py generate-splits \
  --master data/processed/dataset_master.json \
  --output-dir data/processed/splits \
  --sensor V \
  --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42
```

#### C. YOLO 형식 익스포트 (`export-yolo`)
```sh
python scripts/convert_dataset.py export-yolo \
  --master data/processed/dataset_master.json \
  --output-dir data/processed/yolo \
  --splits-dir data/processed/splits
```
영상 크기는 마스터 JSON의 시퀀스별 값을 사용한다. 모든 시퀀스에 같은 크기를 강제하려면 `--image-width W --image-height H`를 추가한다.

#### D. MOT Challenge 형식 익스포트 (`export-mot`)
```sh
python scripts/convert_dataset.py export-mot \
  --master data/processed/dataset_master.json \
  --output-dir data/processed/mot
```

#### E. 데이터셋 통계 및 객체 크기 분포 분석 (`analyze`)
```sh
python scripts/convert_dataset.py analyze \
  --master data/processed/dataset_master.json \
  --output data/processed/dataset_stats.json
```

---

## 4. 마스터 JSON 스키마 구조

아래 `statistics`와 `V_DRONE_001` 항목은 RGB 285개 원본 라벨 및 샘플 영상 헤더에서 실제로 확인한 값이다.

```json
{
  "schema_version": "1.0",
  "created_at": "<ISO-8601 UTC>",
  "classes": {"0": "AIRPLANE", "1": "BIRD", "2": "DRONE", "3": "HELICOPTER"},
  "statistics": {
    "total_sequences": 285,
    "total_frames": 89233,
    "class_box_counts": {"AIRPLANE": 18586, "BIRD": 21775, "DRONE": 36316, "HELICOPTER": 19568}
  },
  "warnings": ["<영상 프레임 수와 라벨 프레임 수 불일치 등>"],
  "sequences": {
    "V_DRONE_001": {
      "sequence_name": "V_DRONE_001",
      "sensor": "V",
      "primary_class": "DRONE",
      "number": 1,
      "distance_bin": "CLOSE",
      "drone_type": "F450",
      "source": "author",
      "is_multi_drone": false,
      "label_file": "V_DRONE_001_LABELS.mat",
      "total_frames": 301,
      "fps": 30.0,
      "image_width": 640,
      "image_height": 512,
      "video_frame_count": 301,
      "video_info_source": "mp4_header",
      "class_box_counts": {"AIRPLANE": 0, "BIRD": 0, "DRONE": 301, "HELICOPTER": 0},
      "frames": [
        {
          "frame_index": 0,
          "timestamp_sec": 0.0,
          "annotations": [
            {"class_id": 2, "class_name": "DRONE", "track_id": 1, "bbox_xywh": [124.93, 22.94, 75.85, 39.2]}
          ]
        }
      ]
    }
  }
}
```

### 4.1 영상 크기·FPS 결정 규칙

| `video_info_source` | 의미 |
|---|---|
| `mp4_header` | `--videos-dir`의 같은 이름 `.mp4` 헤더(`stsd`, `mdhd`, `stts`)에서 읽은 값 |
| `sensor_default_unverified` | 영상이 없어 센서별 기본값(V 640x512, IR 320x256, 30 fps)을 쓴 값. 기본값은 `V_DRONE_001`, `IR_BIRD_001` 두 영상에서만 확인됨 |

YOLO 정규화는 시퀀스별 `image_width/height`를 사용하며, `--image-width/--image-height`는 명시적 덮어쓰기용이다.

### 4.2 Track ID에 대한 주의

원본 라벨에는 객체 ID가 없다. `track_id`는 같은 클래스 안에서 탐욕적 IoU(> 0.05)로 연결해 **파생한 값**이며, ID 번호는 시퀀스 전체에서 고유하다. 해당 클래스 박스가 없는 프레임이 끼면 새 ID가 시작된다. 가까이 교차하는 다수 객체(예: 새 무리)에서는 ID 교환이 생길 수 있어 추적 평가 GT로 쓰기 전 검수가 필요하다.

### 4.3 MATLAB 행렬 저장 순서

한 프레임에 같은 클래스 객체가 N개면 라벨은 N x 4 double 행렬이며 MATLAB은 이를 **열 우선**(`x1..xN, y1..yN, w1..wN, h1..hN`)으로 저장한다. 행 우선으로 읽으면 2개 이상 객체 프레임의 좌표가 뒤섞인다(PR #6 초기 구현의 결함, 실제 파일 검증으로 발견·수정).
