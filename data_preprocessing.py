import pandas as pd
import numpy as np
from datetime import datetime

class BusDataPreprocessor:
    """버스 위치 데이터 전처리 클래스 (노선 기반)"""

    def __init__(self, csv_path: str):
        self.csv_path = csv_path

    def load_data(self) -> pd.DataFrame:
        """CSV 데이터 로드"""
        # vehicleno가 문자열로 로드되도록 dtype 명시
        df = pd.read_csv(self.csv_path, dtype={'vehicleno': str})
        df['collection_time'] = pd.to_datetime(df['collection_time'])
        return df

    def fill_weather_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """날씨 데이터 결측치를 ±20분 내 forward/backward fill"""
        df = df.sort_values('collection_time').copy()
        weather_cols = ['weather', 'temp', 'humidity', 'rain_mm', 'snow_mm']
        for col in weather_cols:
            if col in df.columns:
                df[col] = df[col].ffill(limit=20)
                df[col] = df[col].bfill(limit=20)
        return df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """시간 관련 피처 생성"""
        df = df.copy()
        df['hour'] = df['collection_time'].dt.hour
        df['minute'] = df['collection_time'].dt.minute
        df['day_of_week'] = df['collection_time'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_rush_hour'] = df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
        return df

    # 정류장 사이 이동 시간(target value)
    def calculate_time_between_stops(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        버스별(vehicleno)로 정류장 간 이동 시간을 계산하여 'time_to_next_stop'을 생성합니다.
        """
        # vehicleno가 없는 데이터는 처리가 불가능하므로 제거
        df = df.dropna(subset=['vehicleno']).copy()
        
        # 버스(vehicleno)와 수집 시간으로 정렬
        df = df.sort_values(['vehicleno', 'collection_time'])

        # 각 버스에 대해 nodeid가 바뀔 때마다 새로운 블록 번호를 부여
        df['stop_block'] = (df.groupby('vehicleno')['nodeid'].transform(lambda x: (x != x.shift()).cumsum()))

        # 각 블록의 첫 번째 collection_time을 가져옴
        block_starts = df.groupby(['vehicleno', 'stop_block'])['collection_time'].first()

        # 각 블록의 시작 시간을 한 칸씩 뒤로 밀어 '다음 블록 시작 시간'을 구함
        next_block_starts = block_starts.shift(-1)

        # 이동 시간 계산 (다음 블록 시작 시간 - 현재 블록 시작 시간)
        travel_times = (next_block_starts - block_starts).dt.total_seconds()

        # vehicleno가 달라지는 마지막 블록의 travel_time은 NaN이 되므로 제거
        original_bus_ids = block_starts.index.get_level_values('vehicleno')
        shifted_bus_ids = next_block_starts.index.get_level_values('vehicleno')
        travel_times = travel_times[original_bus_ids == shifted_bus_ids]

        # multi-index를 사용하여 원래 DataFrame에 travel_times를 매핑
        df = df.set_index(['vehicleno', 'stop_block'])
        df['time_to_next_stop'] = df.index.map(travel_times)
        df = df.reset_index()

        # 비현실적인 데이터 제거 (e.g., 30분 초과, 10초 미만)
        df = df[(df['time_to_next_stop'] < 1800) & (df['time_to_next_stop'] > 10)]

        # 임시 컬럼 제거
        df = df.drop(columns=['stop_block'])
        
        return df

    def prepare_training_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """전체 데이터 전처리 파이프라인"""
        df = self.fill_weather_missing(df)
        df = self.add_time_features(df)
        df = self.calculate_time_between_stops(df)

        # 최종적으로 사용할 컬럼들에 대해 결측치 제거
        final_cols = ['time_to_next_stop', 'nodeid', 'routeid', 'hour', 'day_of_week']
        df = df.dropna(subset=final_cols)

        return df