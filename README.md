# 🚍 구미 버스 실시간 추적 & 머신러닝 ETA 예측 시스템

## Gumi City Bus Real-time Tracking & Multi-stop ETA Prediction


버스 GPS 데이터가 끊기더라도 **실시간으로 버스 위치를 예측(PREDICTED MODE)**하고,
사용자가 선택한 **특정 정류장까지 도착 예정 시간(ETA)**을
머신러닝 기반으로 계산하는 지능형 버스 도착 예측 시스템입니다.

이 프로젝트는 다음을 목표로 합니다:

- 실시간 버스 위치 추적 (GPS 끊김 시에도 추적 유지)

- 머신러닝 기반 정류장 기준 다중 정류장 ETA 예측
  
- Flutter 앱에서 활용할 수 있도록 API/예측 모델 모듈화

- 정류장 이동 간 예측 오차 분석 및 성능 평가 자동화

## 대상 버스 노선
> GMB8020: 경운대 -> 인동 차고지, GMB19620: 경운대 -> 구미역, GMB96020: 경운대 -> 사곡역, GMB1020: 왜관남부->구미역

## 📂 프로젝트 구조
```
OP_ML
├── README.md                     # 프로젝트 설명 문서
├── requirements.txt              # 실행에 필요한 기본 패키지 목록
├── requirements-dev.txt          # 개발/실험용 추가 패키지 목록 (선택)

├── bus_collection_script.py      # TAGO + 날씨 API에서 버스 데이터 수집(→ route_based_bus_data.csv)
├── data_collector.py             # CSV/실시간 데이터를 FastAPI 서버(main.py)로 보내는 스크립트
├── data_preprocessing.py         # 수집 데이터 전처리 및 time_to_next_stop 생성
├── train_model.py                # LightGBM + CatBoost 앙상블 모델 학습
├── bus_predictor.py              # 학습된 모델 로드 + 1스텝(정류장→다음 정류장) 예측 엔진
├── bus_tracker.py                # 버스 상태(현재 정류장, PREDICTED 모드 등) 실시간 관리
├── multi_stop_eta.py             # 정류장 기준 multi-stop ETA 계산 (현재→목표 정류장까지 누적 예측)
├── main.py                       # FastAPI 서버 (실시간 API, /api/buses, /api/arrival/{nodeid} 등)
├── evaluate_multi_stop_eta.py    # hop_count(1~10 정류장) 기준 모델 예측 오차 평가 스크립트
├── run_continuous_evaluation.py  # 실시간 서버에 대해 연속 평가/모니터링할 때 사용하는 스크립트
├── route_congestion_features.py  # 노선 혼잡도(평균 속도/지연) 피처 생성 → route_congestion_features.csv
├── segment_avg_travel_time.py    # 국토부 통행시간 API 이용해 area_avg_travel_time 계산/캐시
├── traffic_signal_features.py    # 신호등 데이터로부터 node/segment 단위 신호등 피처 생성
├── check_missing_node_data.py    # 노선/정류장 데이터 누락 여부 확인용 유틸
├── create_route_map.py           # 노선 전체 정류장 목록 수집 → route_map.json 생성
├── run_evaluation.py             # (구 버전) API 기반 단일 모델/arrtime 예측 평가용 스크립트(필요시 참고용)

├── models
│   ├── lgbm_model.pkl            # LightGBM 모델
│   ├── catboost_model.pkl        # CatBoost 모델
│   ├── predictor_metadata.pkl    # 피처 목록, 인코딩 정보 등 메타데이터
│   └── bus_predictor.pkl         # (이전 버전) 단일 모델 저장본(현 구조에서는 lgbm/catboost 조합 사용)

└── data
    ├── bus_arrivals.csv                  # 초기 arrtime 기반 원본 데이터 (구 버전/보조 분석용)
    ├── route_based_bus_data.csv          # 현재 파이프라인에서 사용하는 주요 수집 데이터셋
    ├── processed_route_based_bus_data.csv# 전처리된 route 기반 데이터 (학습/분석용)
    ├── processed_bus_arrivals.csv        # bus_arrivals 전처리 결과 (구 버전)
    ├── historical_averages.csv           # 과거 평균 도착시간 등 참고용 통계
    ├── multi_stop_eval_results.csv       # evaluate_multi_stop_eta.py 실행 결과 (hop별 오차 기록)

    ├── route_map.json                    # 노선별 정류장 시퀀스 (multi_stop_eta, bus_tracker 핵심 입력)
    ├── segment_signal_features.csv       # 정류장-정류장 구간별 신호등 피처
    ├── node_signal_features.csv          # 정류장 주변 신호등 정보(중간 산출물)
    ├── route_congestion_features.csv     # routeid별 혼잡도 피처 (평균 속도/지연 등)
    ├── routes_master_utf8.csv            # 전체 노선 메타데이터 (routeid, 노선 이름 등)
    ├── stops_master_utf8.csv             # 전체 정류장 메타데이터 (nodeid, 이름, 좌표 등)
    ├── routeid_to_rte_id_mapping.json    # TAGO API routeid ↔ 내부 routeid 매핑 정보
    └── 경상북도_구미시_신호등_20250818.csv # 원본 신호등 데이터(traffic_signal_features용 입력)
```

## 🚀 시작하기

### 1. 환경 설정

```bash
# 가상환경 생성 (선택사항)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 패키지 설치
pip install -r requirements.txt
```

### 2. 데이터 준비

bus_collection_script.py는 TAGO + 기상청 API를 호출하여
노선 기반 버스 위치 + 날씨 정보를 주기적으로 수집하고
data/route_based_bus_data.csv 파일을 만듭니다.

```
python bus_collection_script.py

```
이 스크립트는 대략 다음과 같은 컬럼 구조의 CSV를 생성합니다:

- 시간/날씨

- collection_time (수집 시각)
 
- weekday, time_slot
 
- weather, temp, humidity, rain_mm, snow_mm
 
- 버스/정류장 정보
 
- routeid, routenm
 
- vehicleno (차량번호, 고유 ID 역할)
 
- nodeid, nodenm, nodeord

**중요**: 제공해주신 수집 스크립트를 사용하면 자동으로 올바른 형식의 CSV가 생성됩니다.
  
### 3. 모델 학습

```bash
python train_model.py --tune --n_trials 30
```

이 스크립트는:
- 데이터 전처리 (날씨 보간, 중복 버스 분리 등)
- 피처 엔지니어링
- 모델 학습 및 검증
- 모델 저장 (`models/lgbm_model.pkl`, `models/catboost_model.pkl`, `models/predictor_metadata.pkl`, `data/processed_route_based_bus_data.csv`)

### 4. 서버 실행

```bash
python main.py
```

서버가 `http://localhost:8000`에서 실행됩니다.

### 5. 데이터 수집 시작

**옵션 1: 실시간 수집 (기존 수집 스크립트 사용)**

제공해주신 수집 스크립트를 그대로 실행하고, 별도 터미널에서 data_collector를 실행:

```bash
# 터미널 1: 버스 데이터 수집 (TAGO + 날씨)
python bus_collection_script.py

# 터미널 2: CSV → FastAPI 서버로 전달
python data_collector.py \
  --csv data/route_based_bus_data.csv \
  --api http://localhost:8000 \
  --interval 10
```

**옵션 2: 시뮬레이션 모드 (테스트용, 60배속 재생)**

```bash
python data_collector.py \
  --csv data/route_based_bus_data.csv \
  --api http://localhost:8000 \
  --simulate \
  --speed 60     # 60배속 (1분 데이터를 1초에 재생)
```

## 🔌 API 엔드포인트

### 데이터 수신
- `POST /api/bus-arrival` - 단일 버스 데이터 수신
- `POST /api/bus-arrival/batch` - 일괄 버스 데이터 수신

```
[
  {
    "collection_time": "2025-12-07T19:39:06",
    "weekday": "Mon",
    "time_slot": "Evening",
    "weather": "Clear",
    "temp": 4.1,
    "humidity": 55.0,
    "rain_mm": 0.0,
    "snow_mm": 0.0,
    "routeid": "GMB19620",
    "routenm": "196",
    "vehicleno": "경북70자5046",
    "nodeid": "GMB3",
    "nodenm": "경운대학교정문",
    "nodeord": 5
  },
  ...
]
```

### 버스 정보 조회
- `GET /api/buses` - 모든 버스 정보
- `GET /api/buses/route/{route_id}` - 특정 노선 버스
- `GET /api/buses/vehicle/{vehicle_no}` - 특정 차량번호(예: 경북70자5046)의 상태 조회
- `GET /api/arrival/{target_nodeid}?limit=5` - target_nodeid 정류장 기준으로,
                                               현재 추적 중인 버스들의 **도착 예정 시간(ETA)**을 계산하여
                                               ETA가 가까운 순으로 상위 limit개 반환

### 시스템 상태
- `GET /api/status` - 서버 상태 및 통계

### API 문서
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 📊 응답 예시

- /api/buses 
```json
[
  {
    "vehicleno": "경북70자5046",
    "routeid": "GMB19620",
    "routenm": "196",
    "current_nodeid": "GMB3",
    "current_nodenm": "경운대학교정문",
    "current_nodeord": 5,
    "status": "active",
    "last_update": "2025-12-07T19:39:06.123456",
    "predicted_next_stop_nodeid": null,
    "remaining_time_to_next_stop": null
  },
  {
    "vehicleno": "경북70자5538",
    "routeid": "GMB96020",
    "routenm": "960",
    "current_nodeid": "GMB507",
    "current_nodenm": "○○○정류장",
    "current_nodeord": 12,
    "status": "predicted",
    "last_update": "2025-12-07T19:35:01.789012",
    "predicted_next_stop_nodeid": "GMB520",
    "remaining_time_to_next_stop": 94
  }
]
```

- /api/arrival/{target_nodeid}
- 
```bash
curl "http://localhost:8000/api/arrival/GMB130"
```

```json

[
  {
    "vehicleno": "경북70자5046",
    "routeid": "GMB19620",
    "current_nodeid": "GMB3",
    "target_nodeid": "GMB130",
    "remaining_stops": 4,
    "eta_seconds": 267,
    "expected_arrival_time": "2025-12-07T19:43:36.196753"
  },
  {
    "vehicleno": "경북70자5538",
    "routeid": "GMB96020",
    "current_nodeid": "GMB507",
    "target_nodeid": "GMB130",
    "remaining_stops": 11,
    "eta_seconds": 805,
    "expected_arrival_time": "2025-12-07T19:52:33.700302"
  }
]

```

- `status`: `active` (실시간 데이터) 또는 `predicted` (예측 모드)
- `arrtime`: 현재 남은 시간 (초)
- `display_minutes`, `display_seconds`: 화면 표시용

## 🔄 작동 원리

### 1. BusTracker: 실시간 + 예측 모드 상태 관리

1. **data_collector.py**가 TAGO + 날씨 기반 수집 CSV를 읽어
**/api/bus-arrival/batch**로 정기적으로 전송

2. **main.py**가 Pydantic 모델(BusLocationData)로 파싱 후
**BusTracker.process_batch()**에 전달

3. **BusTracker**는 각 **vehicleno**별로 다음 정보를 유지:

- 현재 정류장 ID/이름/순서
  
- 마지막 업데이트 시각

- ACTIVE / PREDICTED 상태
 
- predicted 모드일 경우: 다음 정류장 ID, **predicted_time_to_next_stop**

4. **background_task_loop()**에서 10초마다:

- **check_lost_buses(timeout_seconds=180)**
→ 3분 동안 업데이트가 없으면 PREDICTED 상태로 전환
→ 이 때 **BusArrivalPredictor**로 “현재 정류장→다음 정류장” 소요시간 예측

- **update_predictions()**
→ **remaining_time_to_next_stop**를 감소시키면서
다음 정류장에 도착했다고 판단되면 **current_nodeid**를 한 칸 전진

### 2. Multi-stop ETA: 정류장 기준 도착 시간 예측

multi_stop_eta.py의 MultiStopETACalculator는 다음 과정을 통해
현재 위치 → target_nodeid까지의 ETA를 계산합니다.

1. route_map.json으로 노선의 전체 정류장 시퀀스를 로드

2. 각 버스에 대해:

현재 정류장의 index(current_nodeord)와 target_nodeid의 index를 찾음

사이에 존재하는 정류장 구간들을 나열

3. 각 구간에 대해 1-step 모델을 호출하여 시간 예측:

ACTIVE 모드: BusArrivalPredictor.predict()로 예측

PREDICTED 모드 + 바로 다음 정류장: remaining_time_to_next_stop 사용

4. 모든 구간의 예측 시간을 합산 → eta_seconds

5. 현재 시간 + eta_seconds → expected_arrival_time

한번의 호출에서:

```
BusTracker.get_all_buses()  →  MultiStopETACalculator.predict_eta_for_all_buses()
                           →  ETA 짧은 순으로 정렬 후 상위 N개 반환
```

## 🛠️ 데이터 전처리

### 1. BusDataPreprocessor (data_preprocessing.py)

BusDataPreprocessor는 route_based_bus_data.csv를 기반으로 다음을 수행합니다:

1. 날씨 결측치 보간 (fill_weather_missing)

temp, humidity, rain_mm, snow_mm 등의 결측치를
시간 순서 기준 근처 값으로 보간

2. 시간 피처 생성 (add_time_features)

- hour, minute, day_of_week, weekday, time_slot

- is_weekend, is_rush_hour 등의 Boolean 피처

3. 정류장→다음 정류장 구간 소요 시간 계산 (calculate_time_between_stops)

- 차량별(vehicleno) + 노선별 + 정류장 순서(nodeord)로 그룹핑

- 같은 정류장에 머무르는 구간을 하나의 block으로 보고

- block 시작~끝의 실제 소요 시간 = segment_total_time
 
- 각 row마다 “block 안에서 지금까지 경과한 시간”을 빼서
  time_to_next_stop = segment_total_time - elapsed_since_block_start 계산
 
- 비정상적인 값(너무 크거나/작은 값) 필터링

최종적으로 학습에 필요한 컬럼이 준비된 DataFrame을 반환하고,
train_model.py에서 추가 피처 병합 후 processed_route_based_bus_data.csv로 저장합니다.

### 2. 정적 피처 병합 (혼잡도 + 신호등)

train_model.py에서 전처리 후 다음 CSV와 병합합니다:

1. route_congestion_features.csv

routeid별 혼잡도 통계값

> 예: route_cgst_mean, route_cgst_std, route_cgst_max

2. segment_signal_features.csv

- routeid, from_nodeid, to_nodeid 기준 신호등 피처

> 예:

- 0 seg_signal_cnt_50m, seg_signal_cnt_100m

- seg_has_signal_50m, seg_has_signal_100m

- seg_signal_min_dist_avg (평균 최소 거리)

## 🎓 모델 정보

- **알고리즘**: LightGBM Regressor, CatBoost Regressor
- 앙상블
```python
lgbm_pred = self.lgbm_model.predict(df)[0]
cat_pred  = self.catboost_model.predict(df)[0]
ensemble  = (lgbm_pred + cat_pred) / 2.0
```
- **학습 피처**: 
```python
features = [
    'routeid', 'nodeid', 'nodeord',
    'weekday', 'time_slot', 'is_weekend', 'is_rush_hour',
    'day_of_week', 'hour', 'minute',
    'temp', 'humidity', 'rain_mm', 'snow_mm',
    'area_avg_travel_time',
    'route_cgst_mean', 'route_cgst_std',
    'seg_signal_cnt_50m', 'seg_has_signal_50m',
    'seg_signal_min_dist_avg',
]
```
- 카테고리형 피처: routeid, nodeid, weekday, time_slot
- 나머지는 수치 피처

- **타겟**
```python
target = "time_to_next_stop"  # 현재 시점 기준 다음 정류장까지 남은 시간(초)
```

## 📈 모델 평가 (hop_count 기준 성능)

**evaluate_multi_stop_eta.py**는 route_based_bus_data.csv를 이용해
“1 정류장 앞 ~ 10 정류장 앞”까지의 ETA 예측 오차를 평가합니다.

```
| hop_count |   샘플 수 | mean 오차(초) | median 오차(초) |
| --------: | -----: | ---------: | -----------: |
|         1 | 25,822 |       45.9 |         32.5 |
|         2 | 39,024 |       47.5 |         29.4 |
|         3 | 45,244 |       56.5 |         35.5 |
|         4 | 48,128 |       67.6 |         44.2 |
|         5 | 49,353 |       78.3 |         51.3 |
|         6 | 49,677 |       92.0 |         58.0 |
|         7 | 49,480 |      108.5 |         63.2 |
|         8 | 49,043 |      144.2 |         68.0 |
|         9 | 48,471 |      170.2 |         72.6 |
|        10 | 47,828 |      207.0 |         77.2 |
```

- 1~6 정류장까지는 평균/중앙값 기준 1~1.5분 내외 오차로 매우 양호

- 7정류장 이상부터는 도로 상황/신호등/혼잡도 누적 때문에 오차가 크게 증가하는 것이 정상

## 🔧 커스터마이징

### 타임아웃 설정 변경
`main.py`의 `background_tasks()` 함수에서:
```python
tracker.check_lost_buses(timeout_seconds=180)  # 3분 → 원하는 시간으로 변경
```

### 예측 갱신 간격 변경
`bus_tracker.py`의 `BusTracker` 클래스에서:
```python
self.prediction_interval = 60  # 60초 → 원하는 간격으로 변경
```

### 모델 파라미터 조정
`bus_predictor.py`의 `train()` 메서드에서 모델 파라미터 수정 가능

## 📝 주의사항

1. **정류장 점프 없음**: 버스가 정류장을 건너뛰지 않는다고 가정
2. **시간 순서**: 데이터는 시간순으로 수집되어야 함
3. **메모리**: 많은 버스를 추적할 경우 메모리 사용량 증가
4. **도착 버스 정리**: 30초 이하 남은 버스는 자동 제거

## 🐛 문제 해결

### 모델 로드 실패
```bash
# 모델 재학습
python train_model.py
```

### API 연결 오류
```bash
# 서버 상태 확인
curl http://localhost:8000/api/status
```

### 데이터 수집 안 됨
- CSV 파일 경로 확인
- 파일 권한 확인
- 데이터 형식 확인

## 📄 라이센스

MIT License

## 👥 기여

이슈와 PR을 환영합니다!
