import pandas as pd
import asyncio
import aiohttp
from datetime import datetime
import os
from typing import List, Dict
import time


class BusDataCollector:
    """
    버스 데이터 실시간 수집 → FastAPI 전송
    CSV 파일을 tailing 하며 새로운 row만 API로 보냄
    """

    def __init__(self, csv_path: str, api_url: str = "http://localhost:8000"):
        self.csv_path = csv_path
        self.api_url = api_url
        self.last_position = 0
        self.last_mtime = None

    async def read_new_data(self) -> List[Dict]:
        if not os.path.exists(self.csv_path):
            print(f"CSV 파일 없음: {self.csv_path}")
            return []
        try:
            mtime = os.path.getmtime(self.csv_path)
            if self.last_mtime is not None and mtime == self.last_mtime:
                return []
            self.last_mtime = mtime
            df = pd.read_csv(self.csv_path, dtype={'vehicleno': str, 'routenm': str})
            if self.last_position < len(df):
                new_df = df.iloc[self.last_position:].copy()
                # 필수 필드(nodeid, nodenm, nodeord)가 누락된 행 필터링
                initial_rows = len(new_df)
                new_df.dropna(subset=['nodeid', 'nodenm', 'nodeord'], inplace=True)
                if len(new_df) < initial_rows:
                    print(f"  - 경고: {initial_rows - len(new_df)}개의 행이 필수 필드 누락으로 필터링되었습니다.")

                self.last_position = len(df)
            else:
                return []
            clean_rows = []
            for _, row in new_df.iterrows():
                r = row.copy()
                try: r['collection_time'] = pd.to_datetime(r['collection_time']).isoformat() # doctest: +SKIP
                except Exception: r['collection_time'] = datetime.now().isoformat()
                r = r.where(pd.notnull(r), None)
                clean_rows.append(r.to_dict())
            return clean_rows
        except Exception as e:
            print(f"데이터 읽기 오류: {e}")
            return []

    async def send_to_api(self, data: List[Dict]):
        if not data: return
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{self.api_url}/api/bus-arrival/batch", json=data) as resp:
                    if resp.status == 200:
                        result = await resp.json()
                        print(f"✓ {len(data)}건 전송: {result.get('message')}")
                    else:
                        error_details = await resp.text()
                        print(f"✗ API 상태코드 오류: {resp.status}")
                        print(f"  - 서버 응답: {error_details}")
        except Exception as e:
            print(f"✗ 전송 오류: {e}")

    async def run(self, interval: int = 60):
        print(f"=== 실시간 데이터 수집 시작 (interval={interval}s) ===")
        print(f"CSV: {self.csv_path}")
        print(f"API: {self.api_url}")
        while True:
            try:
                new_data = await self.read_new_data()
                if new_data:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 새 데이터: {len(new_data)}개")
                    await self.send_to_api(new_data)
                else:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] 새 데이터 없음")
            except Exception as e:
                print(f"실시간 루프 오류: {e}")
            await asyncio.sleep(interval)

async def simulate_realtime_data(csv_path: str, api_url: str, speed_multiplier: int):
    if not os.path.exists(csv_path):
        print(f"CSV 없음: {csv_path}")
        return
    df = pd.read_csv(csv_path, dtype={'vehicleno': str, 'routenm': str})
    
    # 시뮬레이션 시작 전, 필수 필드가 누락된 모든 행을 필터링
    initial_rows = len(df)
    df.dropna(subset=['nodeid', 'nodenm', 'nodeord'], inplace=True)
    if len(df) < initial_rows:
        print(f"  - 경고: 시뮬레이션 데이터 중 {initial_rows - len(df)}개의 행이 필수 필드 누락으로 필터링되었습니다.")
    
    df['collection_time'] = pd.to_datetime(df['collection_time'])
    df = df.sort_values('collection_time')
    print(f"=== 시뮬레이션 시작 ({speed_multiplier}x) ===")
    print(f"총 {len(df)} rows")
    idx = 0
    async with aiohttp.ClientSession() as session:
        while idx < len(df):
            cur_time = df['collection_time'].iloc[idx]
            batch = []
            while idx < len(df) and df['collection_time'].iloc[idx] == cur_time:
                row = df.iloc[idx].copy()
                row['collection_time'] = row['collection_time'].isoformat()
                row = row.where(pd.notnull(row), None)
                batch.append(row.to_dict())
                idx += 1
            try:
                async with session.post(f"{api_url}/api/bus-arrival/batch", json=batch) as resp:
                    if resp.status == 200:
                        print(f"[{cur_time}] {len(batch)}건 전송 완료")
                    else:
                        error_details = await resp.text()
                        print(f"[{cur_time}] API 오류: {resp.status}")
                        print(f"  - 서버 응답: {error_details}")
            except Exception as e:
                print(f"전송 오류: {e}")
            if idx < len(df):
                next_time = df['collection_time'].iloc[idx]
                wait = (next_time - cur_time).total_seconds() / speed_multiplier
                await asyncio.sleep(max(0.05, wait))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="버스 데이터 수집 및 전송기")
    parser.add_argument("--csv", default="data/route_based_bus_data.csv", help="읽어올 데이터 CSV 파일 경로")
    parser.add_argument("--api", default="http://localhost:8000", help="데이터를 전송할 FastAPI 서버 주소")
    parser.add_argument("--interval", type=int, default=10, help="실시간 모드에서 CSV 파일을 다시 읽을 간격(초)")
    parser.add_argument("--simulate", action="store_true", help="CSV의 collection_time을 기준으로 시뮬레이션 모드를 실행합니다.")
    parser.add_argument("--speed", type=int, default=60, help="시뮬레이션 속도 배수")
    args = parser.parse_args()

    if args.simulate:
        asyncio.run(simulate_realtime_data(csv_path=args.csv, api_url=args.api, speed_multiplier=args.speed))
    else:
        collector = BusDataCollector(csv_path=args.csv, api_url=args.api)
        asyncio.run(collector.run(interval=args.interval))