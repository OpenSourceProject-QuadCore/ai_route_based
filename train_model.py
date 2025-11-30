#!/usr/bin/env python3
"""
버스 도착 예측 모델 학습 스크립트 (노선 기반)
"""

import os
import sys
import pandas as pd
import asyncio

from data_preprocessing import BusDataPreprocessor
from bus_predictor import BusArrivalPredictor
from segment_avg_travel_time import (
    get_daily_avg_travel_time_with_cache,
    add_area_avg_travel_time_feature,
)



def main():
    print("=" * 60)
    print("구미 버스 도착 예측 모델 학습 (노선 기반)")
    print("=" * 60)
    
    # 경로 설정
    data_path = "route_based_bus_data.csv"
    processed_path = "data/processed_route_based_bus_data.csv"
    model_path = "models/bus_predictor.pkl"
    
    # 디렉토리 생성
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    # 1. 데이터 확인
    if not os.path.exists(data_path):
        print(f"❌ 데이터 파일이 없습니다: {data_path}")
        print("   `python bus_collection_script.py`를 먼저 실행하여 데이터를 수집해주세요.")
        sys.exit(1)
    
    print(f"\n✓ 데이터 파일 확인: {data_path}")
    
    # 2. 데이터 전처리
    print("\n" + "=" * 60)
    print("STEP 1: 데이터 전처리")
    print("=" * 60)
    
    preprocessor = BusDataPreprocessor(data_path)
    
    print("데이터 로딩 중...")
    df = preprocessor.load_data()
    print(f"✓ 원본 데이터: {len(df):,} rows")
    
    print("\n전처리 실행 중...")
    print("  - 날씨 결측치 보간")
    print("  - 시간 피처 생성")
    print("  - 정류장 간 이동 시간 계산 (Target 생성)")
    
    processed_df = preprocessor.prepare_training_data(df)
    print(f"✓ 전처리 완료: {len(processed_df):,} rows")
        
    # --- NEW: 국토부 평균 통행시간 기반 area-level 피처 추가 ---
    print("\n[추가 피처] 평균 통행시간(area_avg_travel_time) 생성 중...")
    daily_avg_data = asyncio.run(get_daily_avg_travel_time_with_cache())  # 어제 날짜 기준
    processed_df = add_area_avg_travel_time_feature(processed_df, daily_avg_data)
    print("✓ area_avg_travel_time 컬럼 추가 완료")
    
        # === 정적 피처: 노선 혼잡도 피처 merge ===
    congestion_path = "route_congestion_features.csv"
    if os.path.exists(congestion_path):
        print("\n정적 피처 병합: 노선 혼잡도(route_cgst_mean) 추가 중...")
        congestion_df = pd.read_csv(congestion_path)

        # routeid 기준으로 merge
        processed_df = processed_df.merge(
            congestion_df[["routeid", "route_cgst_mean", "route_cgst_std", "route_cgst_max"]],
            on="routeid",
            how="left"
        )

        # NaN 처리(Fill) — 10번 노선처럼 혼잡도 없는 노선 대비용
        processed_df["route_cgst_mean"] = processed_df["route_cgst_mean"].fillna(processed_df["route_cgst_mean"].mean())
        processed_df["route_cgst_std"] = processed_df["route_cgst_std"].fillna(0.0)
        processed_df["route_cgst_max"] = processed_df["route_cgst_max"].fillna(0.0)

        print("✓ 혼잡도 피처 병합 완료.")
    else:
        print("\n⚠ route_congestion_features.csv 파일을 찾을 수 없어 혼잡도 피처를 건너뜁니다.")
    
    # 전처리된 데이터 저장
    processed_df.to_csv(processed_path, index=False)
    print(f"✓ 전처리 데이터 저장: {processed_path}")
    
    # 3. 모델 학습
    print("\n" + "=" * 60)
    print("STEP 2: 모델 학습")
    print("=" * 60)
    
    predictor = BusArrivalPredictor(model_path)
    predictor.train(processed_df)
    
    # 4. 모델 저장
    print("\n" + "=" * 60)
    print("STEP 3: 모델 저장")
    print("=" * 60)
    
    predictor.save(model_path)
    
    # 5. 모델 테스트
    print("\n" + "=" * 60)
    print("STEP 4: 모델 테스트")
    print("=" * 60)
    
    # 새로운 스키마에 맞는 샘플 데이터로 예측 테스트
    test_cases = [
        {
            'routeid': 'GMB19620',
            'nodeid': 'GMB53',
            'nodeord': 25,
            'weekday': 'Thu',
            'time_slot': 'afternoon',
            'weather': 'Clear',
            'temp': 15.2,
            'humidity': 49.0,
            'rain_mm': 0.0,
            'snow_mm': 0.0,
            'hour': 12,
            'minute': 46,
            'day_of_week': 3,
            'is_weekend': 0,
            'is_rush_hour': 0,
        },
        {
            'routeid': 'GMB8020',
            'nodeid': 'GMB231',
            'nodeord': 10,
            'weekday': 'Mon',
            'time_slot': 'morning',
            'weather': 'Cloudy',
            'temp': 18.0,
            'humidity': 45.0,
            'rain_mm': 0.0,
            'snow_mm': 0.0,
            'hour': 8,
            'minute': 30,
            'day_of_week': 0,
            'is_weekend': 0,
            'is_rush_hour': 1,
        }
    ]
    
    print("\n테스트 케이스 예측:")
    for i, test in enumerate(test_cases, 1):
        try:
            prediction = predictor.predict(test)
            print(f"\n테스트 {i}:")
            print(f"  노선: {test['routeid']}, 정류장: {test['nodeid']} (순서: {test['nodeord']})")
            print(f"  시간대: {test['weekday']} {test['hour']}:{test['minute']:02d}")
            print(f"  예측된 다음 정류장까지 소요 시간: {prediction:.0f}초 ({prediction/60:.1f}분)")
        except Exception as e:
            print(f"\n테스트 {i} 실패: {e}")
    
    # 6. 완료
    print("\n" + "=" * 60)
    print("학습 완료!")
    print("=" * 60)
    print(f"모델 파일: {model_path}")
    print(f"처리된 데이터: {processed_path}")
    print(f"\n서버 실행 명령:")
    print("  python main.py")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
