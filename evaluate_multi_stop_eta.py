#!/usr/bin/env python3
"""
evaluate_multi_stop_eta.py

멀티 정류장 ETA 로직의 예측 정확도를
'경유 정류장 수(hop_count)' 기준으로 평가하는 스크립트.

- 입력:  data/route_based_bus_data.csv  (실제 수집 데이터)
- 전처리: BusDataPreprocessor.prepare_training_data()
- 예측:  MultiStopETACalculator (multi_stop_eta.py)
- 출력:  data/multi_stop_eval_results.csv

각 row에는 다음 정보가 들어간다:
- routeid, vehicleno
- source_nodeid / target_nodeid
- hop_count (정류장 몇 개 전에서 예측했는지)
- predicted_time_sec / actual_time_sec / abs_error_sec
- predicted_at / arrived_at
"""

import os
from datetime import datetime
from typing import Dict, Any

import pandas as pd
import numpy as np
import asyncio

from data_preprocessing import BusDataPreprocessor
from multi_stop_eta import MultiStopETACalculator
from segment_avg_travel_time import (
    get_daily_avg_travel_time_with_cache,
    compute_global_average_travel_time,
)

# ------------------ 설정값 ------------------ #
MAX_HOPS = 10
INPUT_CSV = "data/route_based_bus_data.csv"
OUTPUT_CSV = "data/multi_stop_eval_results.csv"


def _load_global_area_avg_travel_time() -> float:
    """
    segment_avg_travel_time.py 와 동일한 로직으로
    '구미시 전체 평균 통행시간'을 하나의 스칼라 값으로 구한다.
    (평가 전체에서 공통 상수 피처로 사용)
    """
    try:
        info = asyncio.run(get_daily_avg_travel_time_with_cache())
        items = info.get("items", [])
        avg = compute_global_average_travel_time(items)
        if avg is not None:
            print(f"[정보] 전역 평균 통행시간(area_avg_travel_time) = {avg:.2f}")
            return float(avg)
    except Exception as e:
        print(f"[경고] 평균 통행시간 정보 로드 실패: {e}")

    # 실패 시 적당한 기본값
    print("[정보] area_avg_travel_time 기본값 60.0 사용")
    return 60.0


def main():
    # ----------------------------------------------------------
    # 1. 원본 데이터 로드 + 전처리
    # ----------------------------------------------------------
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"입력 CSV를 찾을 수 없습니다: {INPUT_CSV}")

    print(f"[1] 원본 데이터 로드: {INPUT_CSV}")
    pre = BusDataPreprocessor(INPUT_CSV)
    raw_df = pre.load_data()
    print(f"  - 원본 행 수: {len(raw_df):,}")

    print("[2] 전처리 실행 (날씨 보간 + 시간 피처 + time_to_next_stop)")
    df = pre.prepare_training_data(raw_df)
    print(f"  - 전처리 후 행 수: {len(df):,}")

    # 평가에 꼭 필요한 컬럼 체크
    required_cols = [
        "routeid", "vehicleno",
        "nodeid", "nodeord",
        "collection_time",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"평가에 필요한 컬럼이 없습니다: {missing}")

    # collection_time 타입 보장
    if not np.issubdtype(df["collection_time"].dtype, np.datetime64):
        df["collection_time"] = pd.to_datetime(df["collection_time"])

    # 노선/차량/시간 순 정렬
    df = df.sort_values(["routeid", "vehicleno", "collection_time"]).reset_index(drop=True)

    # ----------------------------------------------------------
    # 2. 전역 평균 통행시간(area_avg_travel_time) 계산
    # ----------------------------------------------------------
    print("[3] 전역 평균 통행시간(area_avg_travel_time) 계산")
    global_area_avg = _load_global_area_avg_travel_time()

    # ----------------------------------------------------------
    # 3. ETA 계산 유틸 초기화
    # ----------------------------------------------------------
    print("[4] MultiStopETACalculator 초기화")
    eta_calc = MultiStopETACalculator(
        route_map_path="data/route_map.json",
        route_congestion_path="data/route_congestion_features.csv",
        segment_signal_path="data/segment_signal_features.csv",
        predictor=None,  # 내부에서 BusArrivalPredictor 로드
    )

    # ----------------------------------------------------------
    # 4. routeid, vehicleno 별로 hop_count 평가
    # ----------------------------------------------------------
    print("[5] hop_count 별 예측 vs 실제 도착 시간 계산")
    records = []

    # groupby 로 각 버스 궤적 단위 처리
    grouped = df.groupby(["routeid", "vehicleno"], sort=False)
    total_groups = len(grouped)
    print(f"  - 차량 궤적 그룹 수: {total_groups:,}")

    for (routeid, vehicleno), group in grouped:
        group = group.sort_values("collection_time").reset_index(drop=True)
        n = len(group)
        if n < 2:
            continue

        for i in range(n):
            src = group.loc[i]
            src_time = src["collection_time"]

            # src 시점의 컨텍스트 구성
            base_ctx: Dict[str, Any] = {
                "now": src_time.to_pydatetime() if hasattr(src_time, "to_pydatetime") else src_time,
                "temp": float(src.get("temp", 15.0)),
                "humidity": float(src.get("humidity", 60.0)),
                "rain_mm": float(src.get("rain_mm", 0.0)),
                "snow_mm": float(src.get("snow_mm", 0.0)),
                "area_avg_travel_time": global_area_avg,
            }
            # weekday / time_slot 컬럼이 있으면 그대로 사용
            if "weekday" in group.columns:
                base_ctx["weekday"] = src["weekday"]
            if "time_slot" in group.columns:
                base_ctx["time_slot"] = src["time_slot"]

            # hop_count = 1 ~ MAX_HOPS
            for hop in range(1, MAX_HOPS + 1):
                j = i + hop
                if j >= n:
                    break

                tgt = group.loc[j]
                tgt_time = tgt["collection_time"]

                # 실제 소요시간(초)
                actual_sec = (tgt_time - src_time).total_seconds()
                if actual_sec <= 0:
                    continue  # 시간 역전 등 이상치 방어

                # src 시점의 "버스 상태"를 BusTracker.get_all_buses() 형태로 흉내냄
                bus_state: Dict[str, Any] = {
                    "vehicleno": str(vehicleno),
                    "routeid": str(routeid),
                    "routenm": str(src.get("routenm", "")),
                    "current_nodeid": str(src["nodeid"]),
                    "current_nodenm": str(src.get("nodenm", "")),
                    "current_nodeord": int(src["nodeord"]),
                    "status": "active",  # 평가에서는 항상 ACTIVE 상태로 가정
                    "last_update": src_time.isoformat(),
                    "predicted_next_stop_nodeid": None,
                    "remaining_time_to_next_stop": None,
                }

                # MultiStopETACalculator 이용해서
                #   src.nodeid → tgt.nodeid 까지 ETA 예측
                pred = eta_calc.predict_eta_for_bus(
                    bus=bus_state,
                    target_nodeid=str(tgt["nodeid"]),
                    base_context=base_ctx,
                )
                if pred is None:
                    continue

                pred_sec = float(pred["eta_seconds"])
                abs_err = abs(pred_sec - actual_sec)

                rec = {
                    "routeid": str(routeid),
                    "vehicleno": str(vehicleno),
                    "source_nodeid": str(src["nodeid"]),
                    "target_nodeid": str(tgt["nodeid"]),
                    "source_nodeord": int(src["nodeord"]),
                    "target_nodeord": int(tgt["nodeord"]),
                    "hop_count": hop,
                    "predicted_time_sec": pred_sec,
                    "actual_time_sec": actual_sec,
                    "abs_error_sec": abs_err,
                    "predicted_at": src_time,
                    "arrived_at": tgt_time,
                }
                records.append(rec)

    # ----------------------------------------------------------
    # 5. 결과 저장
    # ----------------------------------------------------------
    result_df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    result_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[완료] {len(result_df):,}개 샘플을 {OUTPUT_CSV} 에 저장했습니다.")

    # 간단히 hop_count별 MAE를 한 번 찍어보기
    if not result_df.empty:
        summary = result_df.groupby("hop_count")["abs_error_sec"].agg(["count", "mean", "median"])
        print("\n[hop_count 별 오차 통계 (초 단위)]")
        print(summary)


if __name__ == "__main__":
    main()
