import pandas as pd
import os
from tqdm import tqdm

def check_missing_node_data_with_history(csv_path="data/route_based_bus_data.csv"):
    """
    결측치가 있는 행과, 해당 버스의 직전 유효한 위치를 함께 출력하여
    종점 도착 또는 기점 출발 가설을 검증합니다.
    """
    if not os.path.exists(csv_path):
        print(f"오류: '{csv_path}' 파일을 찾을 수 없습니다.")
        return

    print(f"'{csv_path}' 파일에서 결측치 및 이전 위치를 추적합니다...")

    try:
        # nodeord는 숫자 비교를 위해 float으로 읽고, 나머지는 str으로 읽음
        df = pd.read_csv(csv_path, dtype={'vehicleno': str, 'nodeid': str, 'nodenm': str, 'routenm': str, 'routeid': str})
        df['collection_time'] = pd.to_datetime(df['collection_time'])
    except Exception as e:
        print(f"오류: CSV 파일 로드 중 문제가 발생했습니다: {e}")
        return

    # 시간순, 버스별로 정렬
    df.sort_values(['vehicleno', 'collection_time'], inplace=True)
    df.reset_index(inplace=True, drop=True) # 정렬 후 인덱스 재설정

    # nodeid가 비어있는(NaN) 행의 인덱스를 찾음
    missing_indices = df[df['nodeid'].isnull()].index

    if len(missing_indices) == 0:
        print("\n--- 'nodeid'에 결측치가 있는 행이 없습니다. ---")
        return

    print(f"\n--- 총 {len(missing_indices)}개의 'nodeid' 결측치 발견. 이전 위치를 추적합니다. ---")
    
    # tqdm을 사용하여 진행률 표시
    for idx in tqdm(missing_indices, desc="결측치 분석 중"):
        missing_series = df.loc[idx]
        vehicle_no = missing_series['vehicleno']
        
        # 현재 결측치가 발생한 행 이전의 모든 데이터
        prev_df = df.loc[:idx-1]
        
        # 같은 버스 번호를 가지면서, nodeid가 유효했던 마지막 행을 찾음
        last_valid_row = prev_df[
            (prev_df['vehicleno'] == vehicle_no) & 
            (prev_df['nodeid'].notnull())
        ].tail(1)
        
        print("\n" + "="*80)
        print(f"결측치 발생 정보 (인덱스: {idx})")
        print(f"  - 시간: {missing_series['collection_time']}")
        print(f"  - 차량번호: {vehicle_no} ({missing_series['routenm']}번)")
        
        if not last_valid_row.empty:
            last_valid_series = last_valid_row.iloc[0]
            print(f"\n직전 유효 위치 정보 (인덱스: {last_valid_row.index[0]})")
            print(f"  - 시간: {last_valid_series['collection_time']}")
            print(f"  - 정류장 순서 (nodeord): {last_valid_series['nodeord']}")
            print(f"  - 정류장 이름 (nodenm): {last_valid_series['nodenm']}")
        else:
            print("\n>> 이 버스에 대한 이전 유효 위치 정보가 데이터셋에 없습니다. (첫 운행 시작점으로 추정)")
        print("="*80)

if __name__ == "__main__":
    check_missing_node_data_with_history()
