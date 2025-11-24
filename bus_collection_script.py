import asyncio
import aiohttp
import pandas as pd
from datetime import datetime, timedelta
import os
import xml.etree.ElementTree as ET
import time
from typing import List, Dict, Optional, Any

# ====================================================================
# API 및 기본 설정
# ====================================================================
API_SERVICE_KEY = "YLVSZUu2cKyViYb7n1tFI5EniFS9WlP4zrkPIaBwhS0MqU7oSrb9T4OUuSki8hnELMXYjAAAFIaqcn7nJqTbbQ=="
CITY_CODE = "37050"
CSV_PATH = "route_based_bus_data.csv" # 새 데이터 파일 경로
LOOP_INTERVAL_SECONDS = 60

# 추적할 노선 ID 목록
TARGET_ROUTE_IDS = ['GMB8020', 'GMB19620', 'GMB96020', 'GMB1020']

# 구미시 대표 좌표 (날씨 API용)
WEATHER_NX = 91
WEATHER_NY = 107

# ====================================================================
# API 데이터 비동기 호출 함수
# ====================================================================
async def fetch_xml(session: aiohttp.ClientSession, url: str, params: Dict) -> Optional[ET.Element]:
    """주어진 URL과 파라미터로 API를 호출하고 XML 응답을 파싱합니다."""
    common_params = {'serviceKey': API_SERVICE_KEY, '_type': 'xml'}
    try:
        async with session.get(url, params={**common_params, **params}) as response:
            if response.status != 200:
                print(f"  - Error: API Error: Status {response.status} for URL {response.url}")
                return None
            content = await response.text()
            return ET.fromstring(content)
    except aiohttp.ClientError as e:
        print(f"  - Error: Network Error: {e}")
        return None
    except ET.ParseError as e:
        print(f"  - Error: XML Parse Error: {e}")
        return None

async def get_weather_data(session: aiohttp.ClientSession) -> Optional[Dict[str, Any]]:
    """초단기실황 날씨 정보를 가져옵니다."""
    url = "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst"
    now = datetime.now()
    base_date = now.strftime('%Y%m%d')
    base_time = (now - timedelta(hours=1)).strftime('%H') + "30" if now.minute < 30 else now.strftime('%H') + "30"
    params = {'pageNo': '1', 'numOfRows': '1000', 'dataType': 'XML', 'base_date': base_date, 'base_time': base_time, 'nx': str(WEATHER_NX), 'ny': str(WEATHER_NY)}
    xml_root = await fetch_xml(session, url, params)
    if xml_root is None: return None
    result_code = xml_root.findtext('.//resultCode')
    if result_code != '00':
        print(f"  - Error: Weather API Error: {xml_root.findtext('.//resultMsg')} (Code: {result_code})")
        return None
    weather_info = {}
    for item in xml_root.findall('.//item'):
        category, obsr_value = item.findtext('category'), item.findtext('obsrValue')
        if category == 'T1H': weather_info['temp'] = float(obsr_value)
        elif category == 'REH': weather_info['humidity'] = float(obsr_value)
        elif category == 'PTY': weather_info['pty_code'] = int(obsr_value)
        elif category == 'RN1': weather_info['rain_mm_raw'] = obsr_value
        elif category == 'SKY': weather_info['sky_code'] = int(obsr_value)
    return weather_info

async def get_bus_locations_for_route(session: aiohttp.ClientSession, route_id: str) -> List[Dict[str, Any]]:
    """특정 노선의 모든 활성 버스 위치 정보를 가져옵니다."""
    url = "http://apis.data.go.kr/1613000/BusLcInfoInqireService/getRouteAcctoBusLcList"
    params = {'cityCode': CITY_CODE, 'routeId': route_id, 'numOfRows': '1000'}
    xml_root = await fetch_xml(session, url, params)
    if xml_root is None: return []
    
    locations = []
    for item in xml_root.findall('.//item'):
        locations.append({
            'routeid': route_id, # 요청한 route_id를 명시적으로 추가
            'routenm': item.findtext('routenm'),
            'vehicleno': item.findtext('vehicleno'), # 차량 번호 (고유 ID 역할)
            'nodeid': item.findtext('nodeid'),
            'nodenm': item.findtext('nodenm'),
            'nodeord': item.findtext('nodeord'),
        })
    return locations

# ====================================================================
# 수집 데이터 가공
# ====================================================================
def process_weather(weather_data: Optional[Dict]) -> Dict[str, Any]:
    """
    기상청 초단기실황(PTY, SKY) 코드 기반으로 안정적인 날씨 레이블 생성.

    PTY (강수형태):
      0: 없음
      1: 비
      2: 비/눈
      3: 눈
      5: 빗방울
      6: 빗방울/눈날림
      7: 눈날림

    SKY (하늘상태):
      1: 맑음
      3: 구름많음
      4: 흐림
    """
    if weather_data is None:
        return {
            'weather': 'Unknown',
            'temp': -99.0,
            'humidity': -1.0,
            'rain_mm': 0.0,
            'snow_mm': 0.0,
        }

    processed: Dict[str, Any] = {}

    pty = int(weather_data.get('pty_code', 0))
    sky = weather_data.get('sky_code', None)
    if sky is not None:
        try:
            sky = int(sky)
        except ValueError:
            sky = None

    # 1) 강수형태(PTY)를 먼저 본다 (실측값이므로 우선순위 높음)
    if pty == 0:
        # 2) 비/눈이 안 오면 하늘 상태(SKY)로 분류
        if sky == 1:
            processed['weather'] = 'Clear'
        elif sky in (3, 4):
            processed['weather'] = 'Cloudy'
        else:
            # SKY 정보가 없거나 알 수 없으면 맑음으로 처리 (Unknown 최소화)
            processed['weather'] = 'Clear'
    elif pty in (1, 5):
        processed['weather'] = 'Rain'
    elif pty in (2, 6):
        processed['weather'] = 'Rain/Snow'
    elif pty in (3, 7):
        processed['weather'] = 'Snow'
    else:
        processed['weather'] = 'Unknown'

    # 숫자 피처
    processed['temp'] = float(weather_data.get('temp', -99.0))
    processed['humidity'] = float(weather_data.get('humidity', -1.0))

    rain_raw = weather_data.get('rain_mm_raw', '0')
    try:
        rain_val = float(rain_raw) if rain_raw != '강수없음' else 0.0
    except (ValueError, TypeError):
        rain_val = 0.0

    # PTY에 따라 비/눈 분리
    processed['rain_mm'] = rain_val if pty in (1, 2, 4, 5, 6) else 0.0
    processed['snow_mm'] = rain_val if pty in (2, 3, 6, 7) else 0.0

    return processed


def get_time_slot(hour: int) -> str:
    if 5 <= hour < 12: return 'morning'
    if 12 <= hour < 17: return 'afternoon'
    if 17 <= hour < 21: return 'evening'
    return 'night'

# ====================================================================
# CSV 파일 저장
# ====================================================================
def append_to_csv(data: List[Dict], file_path: str):
    if not data: return
    df = pd.DataFrame(data)
    file_exists = os.path.exists(file_path) and os.path.getsize(file_path) > 0
    df.to_csv(file_path, mode='a', header=not file_exists, index=False, encoding='utf-8-sig')

# ====================================================================
# 메인 실행 로직
# ====================================================================
async def collect_and_save_data():
    """노선 기반 버스 위치 데이터 수집 및 저장 파이프라인"""
    start_time = time.time()
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 데이터 수집 시작...")
    
    all_bus_locations = []
    async with aiohttp.ClientSession() as session:
        # 1. 날씨 정보 수집
        raw_weather = await get_weather_data(session)
        weather_info = process_weather(raw_weather)
        print(f"  - 날씨 정보 수집: {weather_info['weather']}, {weather_info['temp']}°C")

        # 2. 각 노선별 버스 위치 정보 동시 수집
        tasks = [get_bus_locations_for_route(session, route_id) for route_id in TARGET_ROUTE_IDS]
        results = await asyncio.gather(*tasks)
        
        now = datetime.now()
        collection_time_iso = now.isoformat()
        current_weekday = now.strftime('%a')
        current_time_slot = get_time_slot(now.hour)

        for route_locations in results:
            for loc in route_locations:
                full_record = {
                    'collection_time': collection_time_iso,
                    'weekday': current_weekday,
                    'time_slot': current_time_slot,
                    **weather_info,
                    **loc # 'routeid', 'routenm', 'vehicleno', 'nodeid', 'nodenm', 'nodeord' 포함
                }
                all_bus_locations.append(full_record)
    
    # 3. CSV 파일에 저장
    if all_bus_locations:
        append_to_csv(all_bus_locations, CSV_PATH)
        print(f"  - {len(all_bus_locations)}건의 버스 위치 정보를 CSV에 저장했습니다.")
    else:
        print("  - 수집된 버스 위치 정보가 없습니다.")
        
    end_time = time.time()
    print(f"  - 수집 완료. (총 소요 시간: {end_time - start_time:.2f}초)")

async def main_loop():
    """메인 루프: 주기적으로 데이터 수집 실행"""
    while True:
        await collect_and_save_data()
        print(f"--- 다음 수집까지 {LOOP_INTERVAL_SECONDS}초 대기 ---")
        await asyncio.sleep(LOOP_INTERVAL_SECONDS)

if __name__ == "__main__":
    try:
        asyncio.run(main_loop())
    except KeyboardInterrupt:
        print("\n프로그램을 종료합니다.")
