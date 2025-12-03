#!/usr/bin/env python3
"""
버스 도착 예측 모델 학습 스크립트 (노선 기반)
"""

import os
import sys
import pandas as pd
import asyncio
import argparse
import numpy as np

import lightgbm as lgb
import catboost as cb
import joblib
import optuna
from sklearn.model_selection import train_test_split

from data_preprocessing import BusDataPreprocessor
from segment_avg_travel_time import (
    get_daily_avg_travel_time_with_cache,
    add_area_avg_travel_time_feature,
)

def main(args):
    print("=" * 60)
    print("구미 버스 도착 예측 모델 학습 (노선 기반)")
    print("=" * 60)
    
    # 경로 설정
    data_path = "data/route_based_bus_data.csv"
    processed_path = "data/processed_route_based_bus_data.csv"
    congestion_path = "data/route_congestion_features.csv"
    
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
    processed_df = preprocessor.prepare_training_data(df)
    print(f"✓ 전처리 완료: {len(processed_df):,} rows")
        
    print("\n[추가 피처] 평균 통행시간(area_avg_travel_time) 생성 중...")
    daily_avg_data = asyncio.run(get_daily_avg_travel_time_with_cache())
    processed_df = add_area_avg_travel_time_feature(processed_df, daily_avg_data)
    print("✓ area_avg_travel_time 컬럼 추가 완료")
    
    if os.path.exists(congestion_path):
        print("\n정적 피처 병합: 노선 혼잡도(route_cgst_mean), 신호등 구간 피처 추가 중...")
        congestion_df = pd.read_csv(congestion_path)
        segment_signal = pd.read_csv("data/segment_signal_features.csv")
        processed_df = processed_df.merge(
            congestion_df[["routeid", "route_cgst_mean", "route_cgst_std", "route_cgst_max"]],
            on="routeid", how="left"
        )
        
        processed_df["route_cgst_mean"] = processed_df["route_cgst_mean"].fillna(processed_df["route_cgst_mean"].mean())
        processed_df["route_cgst_std"] = processed_df["route_cgst_std"].fillna(0.0)
        processed_df["route_cgst_max"] = processed_df["route_cgst_max"].fillna(0.0)
        print("✓ 혼잡도 피처 병합 완료.")

        segment_signal = pd.read_csv("data/segment_signal_features.csv")

        processed_df = processed_df.merge(
            segment_signal,
            left_on=["routeid", "nodeid"],
            right_on=["routeid", "from_nodeid"],
            how="left"
        )

        for r in [50, 100]:
            processed_df[f"seg_signal_cnt_{r}m"] = processed_df[f"seg_signal_cnt_{r}m"].fillna(0)
            processed_df[f"seg_has_signal_{r}m"] = processed_df[f"seg_has_signal_{r}m"].fillna(0)

        processed_df["seg_signal_min_dist_avg"] = processed_df["seg_signal_min_dist_avg"].fillna(999.0)

        print("✓ 혼잡도 피처 병합 완료.")
    else:
        print("\n⚠ .csv 파일을 찾을 수 없어 혼잡도 피처를 건너뜁니다.")
    
    processed_df.to_csv(processed_path, index=False)
    print(f"✓ 전처리 데이터 저장: {processed_path}")

    # 3. 훈련 데이터 준비
    features = [
        'routeid', 'nodeid', 'nodeord', 'weekday', 'time_slot', 'is_weekend',
        'is_rush_hour', 'day_of_week', 'hour', 'minute',
        'temp', 'humidity', 'rain_mm', 'snow_mm',
        'area_avg_travel_time', 'route_cgst_mean', 'route_cgst_std',
        'seg_signal_cnt_50m', 'seg_has_signal_50m', 'seg_signal_min_dist_avg',
    ]
    target = 'time_to_next_stop'
    
    categorical_features = ['routeid', 'nodeid', 'weekday', 'time_slot']
    for col in categorical_features:
        processed_df[col] = processed_df[col].astype('category')

    X = processed_df[features]
    y = processed_df[target]
    
    lgbm_params = {'random_state': 42}
    catboost_params = {'random_state': 42, 'verbose': 0}

    # 4. 하이퍼파라미터 튜닝 (옵션)
    if args.tune:
        print("\n" + "=" * 60)
        print(f"STEP 2: 하이퍼파라미터 튜닝 (n_trials={args.n_trials})")
        print("=" * 60)
        
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        # LightGBM 튜닝
        def objective_lgbm(trial):
            param = {
                'objective': 'regression_l1', 'metric': 'rmse',
                'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'max_depth': trial.suggest_int('max_depth', 5, 12),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
                'random_state': 42
            }
            model = lgb.LGBMRegressor(**param)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                      eval_metric='rmse', callbacks=[lgb.early_stopping(10, verbose=False)])
            return np.sqrt(np.mean((y_val - model.predict(X_val)) ** 2))

        print("\n[1/2] LightGBM 하이퍼파라미터 튜닝 중...")
        study_lgbm = optuna.create_study(direction='minimize')
        study_lgbm.optimize(objective_lgbm, n_trials=args.n_trials)
        lgbm_params.update(study_lgbm.best_params)
        print(f"✓ LightGBM 최적 파라미터: {study_lgbm.best_params}")

        # CatBoost 튜닝
        def objective_catboost(trial):
            param = {
                'iterations': trial.suggest_int('iterations', 200, 1000),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'depth': trial.suggest_int('depth', 4, 10),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
                'random_state': 42, 'verbose': 0
            }
            model = cb.CatBoostRegressor(**param)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                      cat_features=categorical_features, early_stopping_rounds=10)
            return np.sqrt(np.mean((y_val - model.predict(X_val)) ** 2))

        print("\n[2/2] CatBoost 하이퍼파라미터 튜닝 중...")
        study_catboost = optuna.create_study(direction='minimize')
        study_catboost.optimize(objective_catboost, n_trials=args.n_trials)
        catboost_params.update(study_catboost.best_params)
        print(f"✓ CatBoost 최적 파라미터: {study_catboost.best_params}")
    
    # 5. 모델 학습
    print("\n" + "=" * 60)
    print("STEP 3: 최종 모델 학습")
    print("=" * 60)

    # LightGBM 모델 학습
    print("\n[1/2] LightGBM 모델 학습 중...")
    lgbm = lgb.LGBMRegressor(**lgbm_params)
    lgbm.fit(X, y, categorical_feature=categorical_features)
    print("✓ LightGBM 모델 학습 완료")

    # CatBoost 모델 학습
    print("\n[2/2] CatBoost 모델 학습 중...")
    catboost = cb.CatBoostRegressor(**catboost_params)
    catboost.fit(X, y, cat_features=categorical_features)
    print("✓ CatBoost 모델 학습 완료")

    # 6. 메타데이터 및 모델 저장
    print("\n" + "=" * 60)
    print("STEP 4: 메타데이터 및 모델 저장")
    print("=" * 60)
    
    category_maps = {col: X[col].cat.categories.tolist() for col in categorical_features}
    metadata = {
        "feature_columns": features, "categorical_features": categorical_features,
        "category_maps": category_maps,
    }
    
    lgbm_model_path = "models/lgbm_model.pkl"
    catboost_model_path = "models/catboost_model.pkl"
    metadata_path = "models/predictor_metadata.pkl"
    
    joblib.dump(lgbm, lgbm_model_path)
    print(f"✓ LightGBM 모델 저장 완료: {lgbm_model_path}")
    joblib.dump(catboost, catboost_model_path)
    print(f"✓ CatBoost 모델 저장 완료: {catboost_model_path}")
    joblib.dump(metadata, metadata_path)
    print(f"✓ 모델 메타데이터 저장 완료: {metadata_path}")

    # 7. 완료
    print("\n" + "=" * 60)
    print("학습 완료!")
    print("=" * 60)
    print(f"생성된 모델 파일:")
    print(f"  - {lgbm_model_path}\n  - {catboost_model_path}\n  - {metadata_path}")
    print(f"처리된 데이터: {processed_path}")
    print("\n서버 실행 명령:\n  python main.py")
    print("\n" + "=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='버스 도착 예측 앙상블 모델 학습 스크립트')
    parser.add_argument('--tune', action='store_true', help='LightGBM과 CatBoost 모델의 하이퍼파라미터 튜닝을 실행합니다.')
    parser.add_argument('--n_trials', type=int, default=30, help='Optuna 튜닝 시도 횟수')
    args = parser.parse_args()
    main(args)

