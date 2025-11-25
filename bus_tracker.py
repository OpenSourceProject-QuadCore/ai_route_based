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
    
    # 예측 관련 정보
    predicted_next_stop_nodeid: Optional[str] = None
    predicted_time_to_next_stop: Optional[int] = None
    prediction_base_time: Optional[datetime] = None

    def update(self, new_data: Dict):
        """새로운 API 데이터로 버스 상태를 업데이트합니다."""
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
                 congestion_features_path="route_congestion_features.csv"):
        self.predictor = predictor
        self.buses: Dict[str, BusInfo] = {}  # Key: vehicleno
        self.prediction_interval = 60  # 예측 업데이트 간격(초)

        # --- 정적/준-정적 피처 로딩 ---
        # 1. 노선별 정류장 순서 정보 로드
        self.route_map = self._load_route_map(route_map_path)
        print(f"✓ 총 {len(self.route_map)}개의 노선 맵 로드 완료.")

        # 2. 노선별 혼잡도 피처 로드
        self.congestion_features = self._load_congestion_features(congestion_features_path)
        if self.congestion_features is not None:
            print(f"✓ 총 {len(self.congestion_features)}개의 노선 혼잡도 피처 로드 완료.")

        # 3. 지역 일일 평균 통행시간 피처 로드 (API 호출/캐시 사용)
        daily_avg_data = get_daily_avg_travel_time_with_cache()
        self.area_avg_travel_time = compute_global_average_travel_time(daily_avg_data.get("items", []))
        if self.area_avg_travel_time is not None:
            print(f"✓ 지역 평균 통행시간 피처 로드 완료: {self.area_avg_travel_time:.2f}")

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
        for data in batch:
            vehicleno = data.get('vehicleno')
            if not vehicleno:
                continue
            
            active_vehicles.add(vehicleno)

            if vehicleno in self.buses:
                self.buses[vehicleno].update(data)
            else:
                self.buses[vehicleno] = BusInfo(
                    vehicleno=vehicleno,
                    routeid=data['routeid'],
                    routenm=data['routenm'],
                    nodeid=data['nodeid'],
                    nodenm=data['nodenm'],
                    nodeord=int(data['nodeord']),
                    weekday=data.get('weekday'),
                    time_slot=data.get('time_slot'),
                    weather=data.get('weather'),
                    temp=data.get('temp'),
                    humidity=data.get('humidity'),
                    rain_mm=data.get('rain_mm'),
                    snow_mm=data.get('snow_mm'),
                )
        
        # API 응답에 더 이상 나타나지 않는 버스는 추적 목록에서 제거
        inactive_vehicles = set(self.buses.keys()) - active_vehicles
        for vehicleno in inactive_vehicles:
            del self.buses[vehicleno]

    def check_lost_buses(self, timeout_seconds=180):
        """마지막 업데이트 후 일정 시간이 지난 버스를 'PREDICTED' 상태로 전환합니다."""
        now = datetime.now()
        for bus in self.buses.values():
            if bus.status == BusStatus.ACTIVE and (now - bus.last_update).total_seconds() >= timeout_seconds:
                print(f"  - 버스 '{bus.vehicleno}'가 응답 없음. 예측 모드로 전환합니다.")
                bus.status = BusStatus.PREDICTED
                self._predict_bus_location(bus)

    def _predict_bus_location(self, bus: BusInfo):
        """특정 버스의 다음 정류장 도착 시간을 예측합니다."""
        now = datetime.now()
        bus.prediction_base_time = now # 예측 기준 시간 기록

        # 1. 다음 정류장 정보 찾기
        route_stops = self.route_map.get(bus.routeid)
        if not route_stops:
            print(f"  - 예측 실패: '{bus.routeid}' 노선 정보가 없습니다.")
            return

        next_stop = next((s for s in route_stops if s['nodeord'] == bus.nodeord + 1), None)
        
        if not next_stop:
            print(f"  - 예측 중단: '{bus.nodenm}' (순서: {bus.nodeord})은(는) 종점입니다.")
            bus.predicted_next_stop_nodeid = None
            bus.predicted_time_to_next_stop = None
            return

        bus.predicted_next_stop_nodeid = next_stop['nodeid']

        # 2. 모델 예측에 필요한 피처 구성
        if not self.predictor:
            # 예측기 없으면 기본값(60초) 사용
            bus.predicted_time_to_next_stop = 60
            return

        features = {
            # 실시간으로 수집되는 기본 피처
            "routeid": bus.routeid,
            "nodeid": bus.nodeid,
            "nodeord": bus.nodeord,
            "hour": now.hour,
            "minute": now.minute,
            "day_of_week": now.weekday(),
            "is_weekend": 1 if now.weekday() >= 5 else 0,
            "is_rush_hour": 1 if now.hour in [7, 8, 9, 17, 18, 19] else 0,
            # BusInfo 객체에 저장된 환경 피처
            "weekday": bus.weekday,
            "time_slot": bus.time_slot,
            "weather": bus.weather,
            "temp": bus.temp,
            "humidity": bus.humidity,
            "rain_mm": bus.rain_mm,
            "snow_mm": bus.snow_mm,
        }

        # 3. 정적/준-정적 피처 추가 (학습 시점과 동기화)
        # 3-1. 지역 평균 통행시간
        features["area_avg_travel_time"] = self.area_avg_travel_time or 0.0

        # 3-2. 노선 혼잡도
        if self.congestion_features is not None:
            try:
                cgst_stats = self.congestion_features.loc[bus.routeid]
                features["route_cgst_mean"] = cgst_stats["route_cgst_mean"]
                features["route_cgst_std"] = cgst_stats["route_cgst_std"]
                features["route_cgst_max"] = cgst_stats["route_cgst_max"]
            except KeyError:
                # 혼잡도 정보가 없는 노선인 경우, 전체 평균값으로 채우기 (train_model.py와 동일한 논리)
                features["route_cgst_mean"] = self.congestion_features["route_cgst_mean"].mean()
                features["route_cgst_std"] = 0.0
                features["route_cgst_max"] = 0.0
        
        try:
            predicted_time = self.predictor.predict(features)
            bus.predicted_time_to_next_stop = int(predicted_time)
            print(f"  - 예측 완료: '{bus.vehicleno}'는 다음 정류장({next_stop['nodenm']})까지 약 {predicted_time:.0f}초 소요 예상.")
        except Exception as e:
            print(f"  - [ML 예측 실패] {e}")
            bus.predicted_time_to_next_stop = 60 # Fallback

    def update_predictions(self):
        """'PREDICTED' 상태인 버스들의 예측을 주기적으로 업데이트합니다."""
        for bus in self.buses.values():
            if bus.status == BusStatus.PREDICTED:
                # 예측 모드에서는 '시간이 얼마나 흘렀는가'를 보여주는 것이 더 직관적일 수 있음.
                # 또는, 다음 정류장에 도착했을 것으로 예상되면 그 다음 정류장을 예측하는 고도화도 가능.
                # 현재 구현에서는 한 번 예측된 값을 유지. 필요 시 주기적 재예측 로직 추가.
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