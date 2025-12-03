from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum
import os
import json
import pandas as pd

# 학습/예측 피처 동기화를 위해 train_model.py와 동일한 소스에서 피처 로직 가져오기
from segment_avg_travel_time import (
    get_daily_avg_travel_time_with_cache,
    compute_global_average_travel_time,
)


class BusStatus(Enum):
    ACTIVE = "active"       # 실시간 API 데이터로 위치 확인
    PREDICTED = "predicted"   # API 응답이 끊겨 모델로 위치 예측 중


@dataclass
class BusInfo:
    """버스 한 대의 실시간 상태를 저장하는 데이터 클래스 (버스 중심)"""
    # 기본 정보
    vehicleno: str
    routeid: str
    routenm: str
    
    # 현재 위치 정보
    nodeid: str
    nodenm: str
    nodeord: int
    
    # 예측에 필요한 추가 피처
    collection_time: Optional[str] = None
    weekday: Optional[str] = None
    time_slot: Optional[str] = None
    weather: Optional[str] = None
    temp: Optional[float] = None
    humidity: Optional[float] = None
    rain_mm: Optional[float] = None
    snow_mm: Optional[float] = None
    
    # 상태 및 메타 정보
    status: BusStatus = BusStatus.ACTIVE
    last_update: datetime = field(default_factory=datetime.now)
    
    # 데이터 단절 시 예측 관련 정보
    predicted_next_stop_nodeid: Optional[str] = None
    predicted_time_to_next_stop: Optional[int] = None
    prediction_base_time: Optional[datetime] = None

    # 실시간 상시 평가(Shadow Prediction) 관련 정보
    shadow_predicted_time_to_next_stop: Optional[int] = None
    shadow_prediction_base_time: Optional[str] = None # collection_time을 저장
    shadow_prediction_target_nodeid: Optional[str] = None

    def update(self, new_data: Dict):
        """새로운 API 데이터로 버스 상태를 업데이트하고, 필요한 경우 예측-실제 오차를 기록합니다."""
        # --- [데이터 단절] 평가 로직 시작 ---
        if (
            self.status == BusStatus.PREDICTED
            and os.getenv("ENABLE_EVALUATION_LOG") == "1"
            and self.prediction_base_time
            and self.predicted_next_stop_nodeid
        ):
            if new_data['nodeid'] == self.predicted_next_stop_nodeid:
                actual_travel_time = (datetime.now() - self.prediction_base_time).total_seconds()
                predicted_travel_time = self.predicted_time_to_next_stop

                if predicted_travel_time is not None:
                    error_seconds = actual_travel_time - predicted_travel_time
                    
                    print("\n" + "="*60)
                    print(f"[단절 예측 평가] 버스 {self.vehicleno} ({self.routenm}번) 예측-실제 오차:")
                    print(f"  - 구간:           '{self.nodenm}' -> '{new_data['nodenm']}'")
                    print(f"  - 예측 소요 시간: {predicted_travel_time:.0f} 초")
                    print(f"  - 실제 소요 시간: {actual_travel_time:.0f} 초")
                    print(f"  - 오차 (실제-예측): {error_seconds:+.1f} 초")
                    
                    if error_seconds > 10:
                        verdict = "예측이 실제보다 많이 빨랐음 (지연 발생)"
                    elif error_seconds < -10:
                        verdict = "예측이 실제보다 많이 느렸음 (조기 도착)"
                    else:
                        verdict = "정확"
                    print(f"  - 평가:           {verdict}")
                    print("="*60 + "\n")
        # --- [데이터 단절] 평가 로직 끝 ---
        
        # 예측 모드에서 다시 ACTIVE로 전환될 때, 관련 예측 정보 초기화
        if self.status == BusStatus.PREDICTED:
            self.predicted_next_stop_nodeid = None
            self.predicted_time_to_next_stop = None
            self.prediction_base_time = None

        # 위치 및 상태 업데이트
        self.nodeid = new_data['nodeid']
        self.nodenm = new_data['nodenm']
        self.nodeord = int(new_data['nodeord'])
        self.status = BusStatus.ACTIVE
        self.last_update = datetime.now()
        
        # 추가 피처 업데이트
        self.collection_time = new_data.get('collection_time', self.collection_time)
        self.weekday = new_data.get('weekday', self.weekday)
        self.time_slot = new_data.get('time_slot', self.time_slot)
        self.weather = new_data.get('weather', self.weather)
        self.temp = new_data.get('temp', self.temp)
        self.humidity = new_data.get('humidity', self.humidity)
        self.rain_mm = new_data.get('rain_mm', self.rain_mm)
        self.snow_mm = new_data.get('snow_mm', self.snow_mm)


class BusTracker:
    """노선 기반으로 버스를 추적하고, API가 끊기면 위치를 예측하는 클래스"""

    def __init__(self,
                 predictor=None,
                 route_map_path="data/route_map.json",
                 congestion_features_path="data/route_congestion_features.csv"):
        self.predictor = predictor
        self.buses: Dict[str, BusInfo] = {}  # Key: vehicleno
        self.prediction_interval = 60  # 예측 업데이트 간격(초)
        self.area_avg_travel_time: Optional[float] = None  # Async로 초기화될 값
         # 🔹 신호등 구간 피처 로드
        try:
            seg_signal = pd.read_csv("data/segment_signal_features.csv")
            # (routeid, from_nodeid)로 index
            self.segment_signal = seg_signal.set_index(["routeid", "from_nodeid"])
            print(f"[BusTracker] 신호등 구간 피처 로드 완료: {len(seg_signal)}개")
        except FileNotFoundError:
            self.segment_signal = None
            print("[BusTracker] segment_signal_features.csv 를 찾지 못했습니다. 신호등 피처 비활성화.")

        # --- 정적 피처 로딩 (동기) ---
        self.route_map = self._load_route_map(route_map_path)
        print(f"✓ 총 {len(self.route_map)}개의 노선 맵 로드 완료.")

        self.congestion_features = self._load_congestion_features(congestion_features_path)
        if self.congestion_features is not None:
            print(f"✓ 총 {len(self.congestion_features)}개의 노선 혼잡도 피처 로드 완료.")

    @classmethod
    async def create(cls, predictor=None, route_map_path="data/route_map.json", congestion_features_path="route_congestion_features.csv"):
        """비동기 초기화를 포함하는 BusTracker 인스턴스 생성"""
        tracker = cls(predictor, route_map_path, congestion_features_path)
        
        # --- 준-정적 피처 로딩 (비동기) ---
        daily_avg_data = await get_daily_avg_travel_time_with_cache()
        tracker.area_avg_travel_time = compute_global_average_travel_time(daily_avg_data.get("items", []))
        if tracker.area_avg_travel_time is not None:
            print(f"✓ 지역 평균 통행시간 피처 로드 완료: {tracker.area_avg_travel_time:.2f}")
            
        return tracker

    def _load_route_map(self, path: str) -> Dict:
        if not os.path.exists(path):
            print(f"경고: 노선 맵 파일이 없습니다 ({path}). 예측 기능이 제한됩니다.")
            return {}
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _load_congestion_features(self, path: str) -> Optional[pd.DataFrame]:
        """노선별 혼잡도(route_cgst) 피처를 CSV에서 로드"""
        if not os.path.exists(path):
            print(f"경고: 노선 혼잡도 피처 파일이 없습니다 ({path}).")
            return None
        df = pd.read_csv(path)
        # 빠른 조회를 위해 routeid를 인덱스로 설정
        return df.set_index("routeid")

    def process_batch(self, batch: List[Dict]):
        """새로운 데이터 묶음(batch)을 처리하여 버스 상태를 업데이트합니다."""
        active_vehicles = set()
        is_continuous_eval_enabled = os.getenv("ENABLE_CONTINUOUS_EVALUATION") == "1"

        for data in batch:
            vehicleno = data.get('vehicleno')
            if not vehicleno:
                continue
            
            active_vehicles.add(vehicleno)

            # 새 데이터 도착 시, 버스가 이미 추적 중인지 확인
            if vehicleno in self.buses:
                bus = self.buses[vehicleno]
                old_nodeid = bus.nodeid
                
                # --- [실시간 상시 평가] 평가 파트 ---
                if (
                    is_continuous_eval_enabled
                    and bus.shadow_prediction_target_nodeid == data['nodeid']
                    and bus.shadow_prediction_base_time is not None
                ):
                    try:
                        current_collection_time = pd.to_datetime(data['collection_time'])
                        previous_collection_time = pd.to_datetime(bus.shadow_prediction_base_time)
                        actual_time = (current_collection_time - previous_collection_time).total_seconds()
                        
                        predicted_time = bus.shadow_predicted_time_to_next_stop
                        error_seconds = actual_time - predicted_time
                        
                        print("\n" + "-"*60)
                        print(f"[실시간 평가] 버스 {bus.vehicleno} ({bus.routenm}번)")
                        print(f"  - 구간:           '{bus.nodenm}' -> '{data['nodenm']}'")
                        print(f"  - 예측 소요 시간: {predicted_time:.0f} 초")
                        print(f"  - 실제 소요 시간: {actual_time:.0f} 초")
                        print(f"  - 오차 (실제-예측): {error_seconds:+.1f} 초")
                        print("-"*60 + "\n")
                    except Exception as e:
                        print(f"[실시간 평가 오류] {e}")


                # 버스 상태 업데이트
                bus.update(data)
                
                # --- [실시간 상시 평가] 예측 파트 ---
                if is_continuous_eval_enabled and data['nodeid'] != old_nodeid:
                    self._predict_shadow(bus)

            else:
                # 새로운 버스 추적 시작
                new_bus = BusInfo(
                    vehicleno=vehicleno,
                    routeid=data['routeid'],
                    routenm=data['routenm'],
                    nodeid=data['nodeid'],
                    nodenm=data['nodenm'],
                    nodeord=int(data['nodeord']),
                    collection_time=data.get('collection_time'),
                    weekday=data.get('weekday'),
                    time_slot=data.get('time_slot'),
                    weather=data.get('weather'),
                    temp=data.get('temp'),
                    humidity=data.get('humidity'),
                    rain_mm=data.get('rain_mm'),
                    snow_mm=data.get('snow_mm'),
                )
                self.buses[vehicleno] = new_bus
                # 새로 추적 시작한 버스에 대해서도 바로 그림자 예측 수행
                if is_continuous_eval_enabled:
                    self._predict_shadow(new_bus)

        # API 응답에 더 이상 나타나지 않는 버스는 추적 목록에서 제거
        inactive_vehicles = set(self.buses.keys()) - active_vehicles
        for vehicleno in inactive_vehicles:
            if vehicleno in self.buses:
                del self.buses[vehicleno]

    def check_lost_buses(self, timeout_seconds=180):
        """마지막 업데이트 후 일정 시간이 지난 버스를 'PREDICTED' 상태로 전환합니다."""
        now = datetime.now()
        for bus in self.buses.values():
            if bus.status == BusStatus.ACTIVE and (now - bus.last_update).total_seconds() >= timeout_seconds:
                print(f"  - 버스 '{bus.vehicleno}' ({bus.routenm}번)가 응답 없음. 예측 모드로 전환합니다.")
                bus.status = BusStatus.PREDICTED
                self._predict_bus_location(bus)

    def _get_prediction_features(self, bus: BusInfo) -> Dict:
        """예측에 필요한 공통 피처 딕셔너리를 생성합니다."""
        now = datetime.now()
        features = {
            "routeid": bus.routeid,
            "nodeid": bus.nodeid,
            "nodeord": bus.nodeord,
            "hour": now.hour,
            "minute": now.minute,
            "day_of_week": now.weekday(),
            "is_weekend": 1 if now.weekday() >= 5 else 0,
            "is_rush_hour": 1 if now.hour in [7, 8, 9, 17, 18, 19] else 0,
            "weekday": bus.weekday,
            "time_slot": bus.time_slot,
            "weather": bus.weather,
            "temp": bus.temp,
            "humidity": bus.humidity,
            "rain_mm": bus.rain_mm,
            "snow_mm": bus.snow_mm,
        }
        features["area_avg_travel_time"] = self.area_avg_travel_time or 0.0
        if self.congestion_features is not None:
            try:
                cgst_stats = self.congestion_features.loc[bus.routeid]
                features["route_cgst_mean"] = cgst_stats["route_cgst_mean"]
                features["route_cgst_std"] = cgst_stats["route_cgst_std"]
                features["route_cgst_max"] = cgst_stats["route_cgst_max"]
            except KeyError:
                features["route_cgst_mean"] = self.congestion_features["route_cgst_mean"].mean()
                features["route_cgst_std"] = 0.0
                features["route_cgst_max"] = 0.0
        # 기본값
        features["seg_signal_min_dist_avg"] = 999.0
        for r in [50, 100]:
            features[f"seg_signal_cnt_{r}m"] = 0
            features[f"seg_has_signal_{r}m"] = 0

        # 신호등 구간 피처가 로드되어 있다면, routeid + nodeid 기준으로 lookup
        if getattr(self, "segment_signal", None) is not None:
            key = (bus.routeid, bus.nodeid)
            if key in self.segment_signal.index:
                row = self.segment_signal.loc[key]
                features["seg_signal_min_dist_avg"] = float(row["seg_signal_min_dist_avg"])
                for r in [50, 100]:
                    features[f"seg_signal_cnt_{r}m"] = int(row[f"seg_signal_cnt_{r}m"])
                    features[f"seg_has_signal_{r}m"] = int(row[f"seg_has_signal_{r}m"])

        return features

    def _predict_bus_location(self, bus: BusInfo):
        """[데이터 단절 시] 특정 버스의 다음 정류장 도착 시간을 예측합니다."""
        bus.prediction_base_time = datetime.now()
        
        route_stops = self.route_map.get(bus.routeid)
        if not route_stops: return
        next_stop = next((s for s in route_stops if int(s['nodeord']) == bus.nodeord + 1), None)
        
        if not next_stop:
            print(f"  - 예측 중단: '{bus.nodenm}' (순서: {bus.nodeord})은(는) 종점입니다.")
            bus.predicted_next_stop_nodeid = None
            bus.predicted_time_to_next_stop = None
            return

        bus.predicted_next_stop_nodeid = next_stop['nodeid']
        
        if not self.predictor:
            bus.predicted_time_to_next_stop = 60
            return

        features = self._get_prediction_features(bus)
        try:
            predicted_time = self.predictor.predict(features)
            bus.predicted_time_to_next_stop = int(predicted_time)
            print(f"  - 예측 완료: '{bus.vehicleno}' ({bus.routenm}번)는 다음 정류장({next_stop['nodenm']})까지 약 {predicted_time:.0f}초 소요 예상.")
        except Exception as e:
            print(f"  - [ML 예측 실패] {e}")
            bus.predicted_time_to_next_stop = 60

    def _predict_shadow(self, bus: BusInfo):
        """[실시간 상시 평가용] 특정 버스의 다음 정류장 도착 시간을 예측하고 기록합니다."""
        bus.shadow_prediction_base_time = bus.collection_time # 데이터의 타임스탬프를 기준 시간으로 저장
        
        route_stops = self.route_map.get(bus.routeid)
        if not route_stops: return
        next_stop = next((s for s in route_stops if int(s['nodeord']) == bus.nodeord + 1), None)

        if not next_stop:
            bus.shadow_prediction_target_nodeid = None
            bus.shadow_predicted_time_to_next_stop = None
            return
        
        bus.shadow_prediction_target_nodeid = next_stop['nodeid']

        if not self.predictor:
            bus.shadow_predicted_time_to_next_stop = 60
            return
        
        features = self._get_prediction_features(bus)
        try:
            predicted_time = self.predictor.predict(features)
            bus.shadow_predicted_time_to_next_stop = int(predicted_time)
            print(f"  [실시간 예측] 버스 {bus.vehicleno} ({bus.routenm}번): '{bus.nodenm}' -> '{next_stop['nodenm']}' 구간을 약 {predicted_time:.0f}초로 예측.")
        except Exception as e:
            print(f"  - [ML 실시간 예측 실패] {e}")
            bus.shadow_predicted_time_to_next_stop = None
            bus.shadow_prediction_target_nodeid = None

    def update_predictions(self):
        """'PREDICTED' 상태인 버스들의 예측을 주기적으로 업데이트합니다."""
        for bus in self.buses.values():
            if bus.status == BusStatus.PREDICTED:
                pass

    def get_all_buses(self) -> List[dict]:
        """API 응답을 위해 모든 버스의 현재 상태를 반환합니다."""
        result = []
        for bus in self.buses.values():
            record = {
                "vehicleno": bus.vehicleno,
                "routeid": bus.routeid,
                "routenm": bus.routenm,
                "current_nodeid": bus.nodeid,
                "current_nodenm": bus.nodenm,
                "current_nodeord": bus.nodeord,
                "status": bus.status.value,
                "last_update": bus.last_update.isoformat(),
                "predicted_next_stop_nodeid": None,
                "remaining_time_to_next_stop": None,
            }
            if bus.status == BusStatus.PREDICTED and bus.prediction_base_time and bus.predicted_time_to_next_stop is not None:
                elapsed = (datetime.now() - bus.prediction_base_time).total_seconds()
                remaining = max(0, bus.predicted_time_to_next_stop - int(elapsed))
                record["predicted_next_stop_nodeid"] = bus.predicted_next_stop_nodeid
                record["remaining_time_to_next_stop"] = remaining
            
            result.append(record)
        return result
    