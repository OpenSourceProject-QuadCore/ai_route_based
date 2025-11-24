import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

class BusArrivalPredictor:
    """버스 도착 시간 예측 모델 (노선 기반 데이터용)"""

    def __init__(self, model_path: str = "models/bus_predictor.pkl"):
        self.model = None
        self.model_path = model_path
        self.feature_columns = None
        self.label_encoders = {}
        self.unk_token = "UNK"

    def _fit_label_encoder(self, series: pd.Series, col: str) -> None:
        """LabelEncoder를 학습시키고 UNK 토큰을 추가합니다."""
        le = LabelEncoder()
        values = series.astype(str).fillna("NA").unique()
        le.fit(np.append(values, self.unk_token))
        self.label_encoders[col] = le

    def _transform_label_encoder(self, series: pd.Series, col: str) -> np.ndarray:
        """학습된 LabelEncoder를 사용하여 데이터를 변환하고, 새로운 값은 UNK로 처리합니다."""
        le = self.label_encoders[col]
        values = series.astype(str).fillna("NA")
        allowed = set(le.classes_)
        values = values.apply(lambda x: x if x in allowed else self.unk_token)
        return le.transform(values)

    def prepare_features(self, df: pd.DataFrame, training: bool = False) -> pd.DataFrame:
        """범주형 피처를 인코딩합니다."""
        df = df.copy()
        # 'vehicleno'도 범주형 피처로 취급할 수 있으나, 고유값이 너무 많아 모델 복잡도를 높일 수 있으므로 일단 제외.
        categorical_cols = ['routeid', 'nodeid', 'weekday', 'time_slot', 'weather']
        
        if training:
            for col in categorical_cols:
                if col in df.columns:
                    self._fit_label_encoder(df[col], col)
                    df[f"{col}_encoded"] = self._transform_label_encoder(df[col], col)
        else:
            for col in categorical_cols:
                if col in df.columns and col in self.label_encoders:
                    df[f"{col}_encoded"] = self._transform_label_encoder(df[col], col)
        return df

    def train(self, df: pd.DataFrame, target_col: str = 'time_to_next_stop'):
        """새로운 데이터 스키마에 맞춰 모델을 학습합니다."""
        print("피처 인코딩 준비 중...")
        df = self.prepare_features(df, training=True)

        # arrtime, arrprevstationcnt, avg_time_per_station, historic_avg_time_to_next_stop 제거
        # nodeord (정류장 순서)를 중요한 피처로 추가
        feature_cols = [
            'hour', 'minute', 'day_of_week', 'is_weekend', 'is_rush_hour',
            'temp', 'humidity', 'rain_mm', 'snow_mm',
            'nodeord', 'area_avg_travel_time',
        ]


        encoded_cols = [col for col in df.columns if col.endswith("_encoded")]
        feature_cols.extend(encoded_cols)

        self.feature_columns = [c for c in feature_cols if c in df.columns]
        
        # nodeord가 문자열일 수 있으므로 숫자로 변환
        if 'nodeord' in df.columns:
            df['nodeord'] = pd.to_numeric(df['nodeord'], errors='coerce').fillna(0)

        df = df.fillna(0)

        X = df[self.feature_columns]
        y = df[target_col]

        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        print(f"학습 데이터: {len(X_train)} rows")
        print(f"검증 데이터: {len(X_val)} rows")

        self.model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
        self.model.fit(X_train, y_train)

        train_r2, val_r2 = self.model.score(X_train, y_train), self.model.score(X_val, y_val)
        y_pred = self.model.predict(X_val)
        mae = np.mean(np.abs(y_val - y_pred))
        rmse = np.sqrt(np.mean((y_val - y_pred) ** 2))

        print(f"R² Train={train_r2:.4f}, Val={val_r2:.4f}")
        print(f"MAE={mae:.2f}s ({mae/60:.2f}m), RMSE={rmse:.2f}s")

    def predict(self, features: dict) -> float:
        """단일 데이터 포인트에 대한 예측을 수행합니다."""
        if self.model is None:
            raise ValueError("모델이 로드되지 않았습니다.")
        
        try:
            df = pd.DataFrame([features])
            
            # nodeord가 문자열일 수 있으므로 숫자로 변환
            if 'nodeord' in df.columns:
                df['nodeord'] = pd.to_numeric(df['nodeord'], errors='coerce').fillna(0)
            
            df = self.prepare_features(df, training=False)
            
            # 학습 시 사용된 모든 피처가 df에 있는지 확인하고, 없으면 0으로 채움
            for col in self.feature_columns:
                if col not in df.columns:
                    df[col] = 0
            
            df = df.fillna(0)

            pred = float(self.model.predict(df[self.feature_columns])[0])
            return max(pred, 0)
        except Exception as e:
            print(f"[예측 오류] {e}")
            # 단순화된 Fallback: 예측 실패 시 기본값 180초 반환
            return 180.0

    def save(self, path: str = None):
        """모델과 관련 객체들을 저장합니다."""
        save_path = path or self.model_path
        joblib.dump({
            "model": self.model,
            "feature_columns": self.feature_columns,
            "label_encoders": self.label_encoders,
            "unk_token": self.unk_token
        }, save_path)
        print(f"모델 저장 완료: {save_path}")

    def load(self, path: str = None):
        """모델과 관련 객체들을 로드합니다."""
        load_path = path or self.model_path
        data = joblib.load(load_path)
        self.model = data['model']
        self.feature_columns = data['feature_columns']
        self.label_encoders = data['label_encoders']
        self.unk_token = data.get('unk_token', "UNK")
        print(f"모델 로드 완료: {load_path}")
        return self