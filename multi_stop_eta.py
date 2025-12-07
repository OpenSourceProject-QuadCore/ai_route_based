#!/usr/bin/env python3
"""
multi_stop_eta.py

여러 정류장을 한 번에 고려해서
- 특정 정류장(target_nodeid) 기준으로 버스 도착 ETA를 계산하고
- (현재 정류장 → 다음 정류장) 1스텝 예측 모델을 여러 구간에 걸쳐 누적해서
  총 소요 시간을 구하는 유틸리티.
- 프론트앤드에서 주기적 재호출이 필요.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import json
import os

import pandas as pd

from bus_predictor import BusArrivalPredictor


class MultiStopETACalculator:
    def __init__(
        self,
        route_map_path: str = "data/route_map.json",
        route_congestion_path: str = "data/route_congestion_features.csv",
        segment_signal_path: str = "data/segment_signal_features.csv",
        predictor: Optional[BusArrivalPredictor] = None,
    ) -> None:
        # --- 1) 노선별 정류장 시퀀스(route_map) ---
        if not os.path.exists(route_map_path):
            raise FileNotFoundError(
                f"route_map 파일을 찾을 수 없습니다: {route_map_path}"
            )
        with open(route_map_path, "r", encoding="utf-8") as f:
            # { routeid: [ { "nodeid": ..., "nodenm": ..., "nodeord": ... }, ... ] }
            self.route_map: Dict[str, List[Dict[str, Any]]] = json.load(f)

        # --- 2) 노선별 혼잡도(route_congestion_features.csv) ---
        self.route_cgst_df: Optional[pd.DataFrame] = None
        self._route_cgst_global_mean: float = 0.0
        if route_congestion_path and os.path.exists(route_congestion_path):
            df = pd.read_csv(route_congestion_path)
            if {"routeid", "route_cgst_mean", "route_cgst_std"}.issubset(df.columns):
                df["routeid"] = df["routeid"].astype(str)
                self.route_cgst_df = df.set_index("routeid")
                # 전역 평균 (fallback 용)
                self._route_cgst_global_mean = float(df["route_cgst_mean"].mean())

        # --- 3) 정류장 구간별 신호등 피처(segment_signal_features.csv) ---
        # bus_tracker.py 와 동일하게 (routeid, from_nodeid) 를 index 로 사용
        self.segment_signal_df: Optional[pd.DataFrame] = None
        if segment_signal_path and os.path.exists(segment_signal_path):
            seg_df = pd.read_csv(segment_signal_path)
            if {"routeid", "from_nodeid"}.issubset(seg_df.columns):
                seg_df["routeid"] = seg_df["routeid"].astype(str)
                seg_df["from_nodeid"] = seg_df["from_nodeid"].astype(str)
                self.segment_signal_df = seg_df.set_index(["routeid", "from_nodeid"])

        # --- 4) 예측 모델 (앙상블) ---
        #  - 외부에서 predictor 를 넘겨주면 그대로 사용하고,
        #    아니면 내부에서 새로 로드합니다.
        if predictor is not None:
            self.predictor = predictor
        else:
            self.predictor = BusArrivalPredictor()
            self.predictor.load(model_dir="models")

    # ============================================================
    # 내부 유틸
    # ============================================================
    def _get_route_stops(self, routeid: str) -> List[Dict[str, Any]]:
        return self.route_map.get(str(routeid), [])

    def _get_stop_index(self, routeid: str, nodeid: str) -> Optional[int]:
        """route_map 에서 nodeid 의 인덱스를 찾는다."""
        stops = self._get_route_stops(routeid)
        if not stops:
            return None
        nodeid = str(nodeid)
        for i, stop in enumerate(stops):
            if str(stop.get("nodeid")) == nodeid:
                return i
        return None

    def _get_route_congestion(self, routeid: str) -> Dict[str, float]:
        """
        routeid 에 대한 혼잡도 피처를 반환.
        - route_cgst_mean / route_cgst_std
        - 없으면 전역 평균 / 0.0
        """
        out = {
            "route_cgst_mean": 0.0,
            "route_cgst_std": 0.0,
        }
        if self.route_cgst_df is None:
            return out

        routeid = str(routeid)
        try:
            row = self.route_cgst_df.loc[routeid]
            out["route_cgst_mean"] = float(row.get("route_cgst_mean", self._route_cgst_global_mean))
            out["route_cgst_std"] = float(row.get("route_cgst_std", 0.0))
        except KeyError:
            out["route_cgst_mean"] = self._route_cgst_global_mean
            out["route_cgst_std"] = 0.0
        return out

    def _get_segment_signal(self, routeid: str, from_nodeid: str) -> Dict[str, Any]:
        """
        (routeid, from_nodeid) 기준으로 segment_signal_features 를 lookup.
        - train_model.py 에서 실제로 사용하는 피처:
            seg_signal_min_dist_avg
            seg_signal_cnt_50m
            seg_has_signal_50m
        - 100m 피처도 있으면 같이 채워두되, 모델은 사용하지 않을 수 있음.
        """
        # 기본값 (bus_tracker 와 동일한 디폴트 사용)
        result: Dict[str, Any] = {
            "seg_signal_min_dist_avg": 999.0,
            "seg_signal_cnt_50m": 0,
            "seg_has_signal_50m": 0,
            "seg_signal_cnt_100m": 0,
            "seg_has_signal_100m": 0,
        }
        if self.segment_signal_df is None:
            return result

        key = (str(routeid), str(from_nodeid))
        if key not in self.segment_signal_df.index:
            return result

        row = self.segment_signal_df.loc[key]
        # 최소 거리 평균
        if "seg_signal_min_dist_avg" in row:
            result["seg_signal_min_dist_avg"] = float(row["seg_signal_min_dist_avg"])

        # 반경별 카운트 / has_signal
        for r in (50, 100):
            cnt_col = f"seg_signal_cnt_{r}m"
            has_col = f"seg_has_signal_{r}m"
            if cnt_col in row:
                result[cnt_col] = int(row[cnt_col])
            if has_col in row:
                result[has_col] = int(row[has_col])

        return result

    def _derive_time_slot(self, hour: int) -> str:
        if 5 <= hour < 12:
            return "morning"
        if 12 <= hour < 17:
            return "afternoon"
        if 17 <= hour < 21:
            return "evening"
        return "night"

    def _build_features_for_segment(
        self,
        base_context: Dict[str, Any],
        routeid: str,
        from_stop: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        (routeid, from_stop.nodeid → 다음 정류장) 구간 하나에 대한 feature dict 생성.

        train_model.py 의 feature_columns 와 타입을 맞추는 것이 핵심:
            ['routeid', 'nodeid', 'nodeord', 'weekday', 'time_slot', 'is_weekend',
             'is_rush_hour', 'day_of_week', 'hour', 'minute',
             'temp', 'humidity', 'rain_mm', 'snow_mm',
             'area_avg_travel_time', 'route_cgst_mean', 'route_cgst_std',
             'seg_signal_cnt_50m', 'seg_has_signal_50m', 'seg_signal_min_dist_avg']
        """
        now: datetime = base_context["now"]

        # 시간 관련
        hour = int(now.hour)
        minute = int(now.minute)
        day_of_week = int(now.weekday())  # 0=월, 6=일
        is_weekend = 1 if day_of_week >= 5 else 0
        is_rush_hour = 1 if hour in (7, 8, 9, 17, 18, 19) else 0

        # 요일/타임슬롯: base_context 에 값이 있으면 우선 사용
        weekday = base_context.get("weekday")
        if weekday is None:
            weekday = now.strftime("%a")  # 예: 'Mon', 'Tue'

        time_slot = base_context.get("time_slot")
        if time_slot is None:
            time_slot = self._derive_time_slot(hour)

        # 날씨 / 평균 통행시간
        temp = float(base_context.get("temp", 15.0))
        humidity = float(base_context.get("humidity", 60.0))
        rain_mm = float(base_context.get("rain_mm", 0.0))
        snow_mm = float(base_context.get("snow_mm", 0.0))
        area_avg_travel_time = float(base_context.get("area_avg_travel_time", 60.0))

        # 혼잡도 피처
        cgst = self._get_route_congestion(routeid)

        # 신호등 피처
        seg_signal = self._get_segment_signal(routeid, from_stop["nodeid"])

        features: Dict[str, Any] = {
            "routeid": str(routeid),
            "nodeid": str(from_stop["nodeid"]),
            "nodeord": int(from_stop.get("nodeord", 0)),
            "weekday": weekday,
            "time_slot": time_slot,
            "is_weekend": is_weekend,
            "is_rush_hour": is_rush_hour,
            "day_of_week": day_of_week,
            "hour": hour,
            "minute": minute,
            "temp": temp,
            "humidity": humidity,
            "rain_mm": rain_mm,
            "snow_mm": snow_mm,
            "area_avg_travel_time": area_avg_travel_time,
            "route_cgst_mean": cgst["route_cgst_mean"],
            "route_cgst_std": cgst["route_cgst_std"],
            "seg_signal_cnt_50m": seg_signal["seg_signal_cnt_50m"],
            "seg_has_signal_50m": seg_signal["seg_has_signal_50m"],
            "seg_signal_min_dist_avg": seg_signal["seg_signal_min_dist_avg"],
        }

        return features

    # ============================================================
    # 외부 공개 메서드: ETA 계산
    # ============================================================
    def predict_eta_for_bus(
        self,
        bus: Dict[str, Any],
        target_nodeid: str,
        base_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        단일 버스에 대해 현재 위치 → target_nodeid 까지의 ETA(초)를 예측.

        bus: BusTracker.get_all_buses() 가 반환하는 dict 한 줄과 동일한 형태를 가정:
            {
                "vehicleno": ...,
                "routeid": ...,
                "current_nodeid": ...,
                "current_nodenm": ...,
                "current_nodeord": ...,
                "status": "active" | "predicted",
                "last_update": "...",
                "predicted_next_stop_nodeid": ...,
                "remaining_time_to_next_stop": ...
            }
        """
        routeid = bus["routeid"]
        route_stops = self._get_route_stops(routeid)
        if not route_stops:
            return None

        current_nodeid = bus["current_nodeid"]
        cur_idx = self._get_stop_index(routeid, current_nodeid)
        tgt_idx = self._get_stop_index(routeid, target_nodeid)

        if cur_idx is None or tgt_idx is None:
            return None
        if cur_idx >= tgt_idx:
            # 이미 target 정류장을 지난 버스
            return None

        # base_context 기본값
        if base_context is None:
            base_context = {}
        if "now" not in base_context:
            base_context["now"] = datetime.now()

        now: datetime = base_context["now"]
        total_eta = 0.0

        # --- 1) 현재 → 다음 정류장 (첫 구간) ---
        next_idx = cur_idx + 1
        remaining_first = bus.get("remaining_time_to_next_stop")
        status = str(bus.get("status", "")).lower()

        if status == "predicted" and remaining_first is not None:
            # 이미 예측 모드에서 '다음 정류장까지 남은 시간' 이 계산되어 있는 경우 그대로 사용
            total_eta += float(remaining_first)
        else:
            # ACTIVE 이거나 남은시간 정보가 없으면 1스텝 모델 호출
            from_stop = route_stops[cur_idx]
            feat = self._build_features_for_segment(base_context, routeid, from_stop)
            total_eta += float(self.predictor.predict(feat))

        # --- 2) 이후 구간들 (next_idx → tgt_idx-1) ---
        for i in range(next_idx, tgt_idx):
            from_stop = route_stops[i]
            feat = self._build_features_for_segment(base_context, routeid, from_stop)
            total_eta += float(self.predictor.predict(feat))

        expected_arrival_time = now + timedelta(seconds=total_eta)
        remaining_stops = tgt_idx - cur_idx

        return {
            "vehicleno": bus["vehicleno"],
            "routeid": routeid,
            "current_nodeid": current_nodeid,
            "target_nodeid": target_nodeid,
            "remaining_stops": remaining_stops,
            "eta_seconds": int(round(total_eta)),
            "expected_arrival_time": expected_arrival_time.isoformat(),
        }

    def predict_eta_for_all_buses(
        self,
        buses: List[Dict[str, Any]],
        target_nodeid: str,
        base_context: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        BusTracker.get_all_buses() 결과 전체에 대해
        각 버스가 target_nodeid 까지 도착하는 ETA를 계산하고,
        ETA 짧은 순으로 정렬해서 반환한다.
        """
        if base_context is None:
            base_context = {}
        if "now" not in base_context:
            base_context["now"] = datetime.now()

        results: List[Dict[str, Any]] = []
        for bus in buses:
            r = self.predict_eta_for_bus(bus, target_nodeid, base_context)
            if r is not None:
                results.append(r)

        results.sort(key=lambda x: x["eta_seconds"])
        return results
