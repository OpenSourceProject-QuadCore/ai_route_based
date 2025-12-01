import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import joblib
import warnings
import optuna

warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import joblib
import warnings

warnings.filterwarnings('ignore')

class BusArrivalPredictor:
    """
    버스 도착 시간 예측 앙상블 모델 (LGBM + CatBoost)
    - 이 클래스는 학습된 모델을 로드하여 예측하는 역할만 담당합니다.
    - 학습은 train_model.py 스크립트를 참고하세요.
    """

    def __init__(self):
        self.lgbm_model = None
        self.catboost_model = None
        self.feature_columns = None
        self.categorical_features = None
        self.category_maps = None

    def load(self, model_dir: str = "models"):
        """
        학습된 앙상블 모델과 메타데이터를 로드합니다.
        
        :param model_dir: 모델 파일들이 저장된 디렉토리
        """
        lgbm_path = f"{model_dir}/lgbm_model.pkl"
        catboost_path = f"{model_dir}/catboost_model.pkl"
        metadata_path = f"{model_dir}/predictor_metadata.pkl"
        
        print("앙상블 모델 로딩 중...")
        try:
            self.lgbm_model = joblib.load(lgbm_path)
            print(f"✓ LightGBM 모델 로드 완료: {lgbm_path}")
            
            self.catboost_model = joblib.load(catboost_path)
            print(f"✓ CatBoost 모델 로드 완료: {catboost_path}")
            
            metadata = joblib.load(metadata_path)
            self.feature_columns = metadata['feature_columns']
            self.categorical_features = metadata['categorical_features']
            self.category_maps = metadata['category_maps']
            print(f"✓ 모델 메타데이터 로드 완료: {metadata_path}")
            
            print("✓ 앙상블 모델 로드 성공!")
            return self
        except FileNotFoundError as e:
            print(f"❌ 모델 파일 로드 실패: {e}. 'train_model.py'를 먼저 실행하여 모델을 학습해주세요.")
            raise

    def predict(self, features: dict) -> float:
        """
        단일 데이터 포인트에 대한 앙상블 예측을 수행합니다.
        
        :param features: 예측에 사용할 피처 딕셔너리
        :return: 예측된 소요 시간 (초)
        """
        if not all([self.lgbm_model, self.catboost_model, self.feature_columns]):
            raise ValueError("모델이 로드되지 않았습니다. load() 메서드를 먼저 호출해주세요.")

        try:
            # 딕셔너리를 DataFrame으로 변환
            df = pd.DataFrame([features])
            
            # 누락된 피처가 있으면 0으로 채우기
            for col in self.feature_columns:
                if col not in df.columns:
                    df[col] = 0

            # 범주형 피처 처리
            for col in self.categorical_features:
                if col in df.columns:
                    # 학습 시 사용된 카테고리 정보로 변환
                    cat_type = pd.CategoricalDtype(categories=self.category_maps[col], ordered=True)
                    df[col] = df[col].astype(cat_type)

            # 피처 순서 맞추기
            df = df[self.feature_columns]

            # 두 모델로부터 예측
            lgbm_pred = self.lgbm_model.predict(df)[0]
            catboost_pred = self.catboost_model.predict(df)[0]
            
            # 예측 결과 평균내기 (앙상블)
            ensemble_pred = (lgbm_pred + catboost_pred) / 2.0
            
            return max(ensemble_pred, 0)  # 예측값은 0 이상이어야 함

        except Exception as e:
            print(f"[예측 오류] 입력 데이터 확인 필요: {e}")
            # 오류 발생 시 기본값 반환 (예: 180초)
            return 180.0