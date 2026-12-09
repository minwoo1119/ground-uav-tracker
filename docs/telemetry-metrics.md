# 프레임별 성능·지연 텔레메트리 로깅

`MetricsAggregator`와 `CsvMetricsWriter`는 `TrackingPipeline`이 프레임마다 측정한 `FrameMetrics`를 집계해 콘솔 지연 요약(`p50/p95/max`)과 선택적 CSV 파일(`--output-metrics <path>`)로 기록합니다.

## 측정 경계

`TrackingPipeline::run`은 프레임마다 `std::chrono::steady_clock`으로 세 구간을 기록합니다.

- `detection_us`: `IDetector::detect(frame)` 실행 시간(마이크로초)
- `tracking_us`: `ITracker::update(frame, detections)` 실행 시간(마이크로초)
- `processing_us`: `detect` 시작부터 `update` 완료까지의 전체 시간(마이크로초)

영상 디코딩(`IFrameSource::next`), MOT 텍스트 기록(`ITrackSink`), CSV 기록(`IMetricsSink`), 오버레이 렌더링 및 영상 인코딩(`IFrameObserver`) 시간은 포함하지 않습니다. 따라서 이 수치는 전체 FPS나 end-to-end latency 달성 근거로 해석하지 않습니다.

## CSV 스키마

`CsvMetricsWriter`는 시스템 로캘의 영향을 받지 않도록 `std::locale::classic()`으로 고정된 7열 CSV를 기록합니다.

```text
frame_id,captured_at_us,detection_count,track_count,detection_us,tracking_us,processing_us
```

- `frame_id`: 1부터 시작하는 프레임 번호
- `captured_at_us`: 단조 증가 타임스탬프(마이크로초)
- `detection_count`, `track_count`: 해당 프레임의 검출 수와 활성 트랙 수
- `detection_us`, `tracking_us`, `processing_us`: 비음수 구간 소요 시간(마이크로초)

## 지연 통계 집계 방식

`compute_latency_stats`는 샘플을 오름차순 정렬한 뒤 `min_us`, `mean_us`, `max_us`와 nearest-rank 백분위(`p50_us`, `p95_us`, `p99_us`)를 계산합니다.

- 길이 $N$인 정렬 배열에서 백분위 $p \in (0, 100]$의 1-based 순위는 $\max(1, \lceil \frac{p}{100} N \rceil)$이며, 0-based 인덱스는 $\min(N - 1, \text{rank} - 1)$입니다.
- 샘플이 비어 있으면 모든 통계 필드는 0을 반환합니다.

## CLI 실행

`--output-metrics <path>`는 `--replay-mot`와 `--config --input` 양쪽에서 모두 사용할 수 있습니다.

```powershell
# 실제 영상 추론 + MOT 트랙 + 오버레이 영상 + 프레임별 지연 CSV
$env:PATH="C:\path\to\opencv\build\x64\vc16\bin;$env:PATH"
build-onnx\Release\uav-tracker.exe `
  --config configs\local-runtime.yaml `
  --input data\raw\sample.mp4 `
  --output-tracks outputs\sample-tracks.txt `
  --output-video outputs\sample-overlay.avi `
  --output-metrics outputs\sample-metrics.csv

# MOT 리플레이 + 프레임별 지연 CSV
build-cpu\Release\uav-tracker.exe `
  --replay-mot data\processed\mot\V_DRONE_001 `
  --output-metrics outputs\replay-metrics.csv
```

## 안전 규칙과 오류 경계

- **확장자 제한**: `.csv`(대소문자 무시)만 허용합니다.
- **덮어쓰기 방지**: 출력 파일이 이미 있으면 기존 파일을 변경하지 않고 거부합니다.
- **경로 충돌 방지**: 입력 영상, MOT 시퀀스 파일(`seqinfo.ini`, `gt/gt.txt`), `--output-tracks`, `--output-video`와 동일한 경로는 거부합니다.
- **부모 디렉터리 미자동 생성**: 부모 디렉터리가 없으면 오류를 반환합니다.
- **유효성 검증**: `frame_id == 0` 또는 음수 소요 시간은 기록하지 않고 예외를 발생시킵니다.

## 미구현 범위

- CPU/GPU 사용률, 메모리 사용량, 전력·온도 수집(추후 Jetson Orin Nano 환경에서 별도 확장)
- 합격 기준(FPS/latency 임계치) 판정 및 로그 자동 정리 정책
