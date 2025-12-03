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
        df = df.dropna(subset=['vehicleno']).copy()
        df = df.sort_values(['vehicleno', 'collection_time'])

        df['stop_block'] = (
            df.groupby('vehicleno')['nodeid']
            .transform(lambda x: (x != x.shift()).cumsum())
        )

        # 1) 블록 시작 시간, 다음 블록 시작 시간
        block_starts = df.groupby(['vehicleno', 'stop_block'])['collection_time'].first()
        next_block_starts = block_starts.shift(-1)

        # 2) 블록 시작 기준 전체 구간 시간 (초)
        travel_times = (next_block_starts - block_starts).dt.total_seconds()

        # 다른 버스로 넘어가는 마지막 블록은 제외
        original_bus_ids = block_starts.index.get_level_values('vehicleno')
        shifted_bus_ids = next_block_starts.index.get_level_values('vehicleno')
        travel_times = travel_times[original_bus_ids == shifted_bus_ids]

        # 3) 각 row에 block_start를 붙이고, 경과 시간 계산
        block_starts_df = block_starts.to_frame('block_start_time')
        df = df.set_index(['vehicleno', 'stop_block'])
        df = df.join(block_starts_df)

        # 이 row가 속한 블록의 전체 구간 시간
        df['segment_total_time'] = df.index.map(travel_times)

        # 이 row 시점까지 경과한 시간
        df['elapsed_since_block_start'] = (
            df['collection_time'] - df['block_start_time']
        ).dt.total_seconds()

        # 4) "지금" 기준 다음 정류장까지 남은 시간
        df['time_to_next_stop'] = df['segment_total_time'] - df['elapsed_since_block_start']

        # 음수/너무 긴 값 필터링
        df = df[(df['time_to_next_stop'] < 1800) & (df['time_to_next_stop'] > 10)]

        # 임시 컬럼 제거
        df = df.reset_index().drop(columns=['stop_block', 'block_start_time',
                                            'segment_total_time', 'elapsed_since_block_start'])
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