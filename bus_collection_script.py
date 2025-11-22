import asyncio
import aiohttp
import pandas as pd
from datetime import datetime, timedelta
import os
import xml.etree.ElementTree as ET
import time
from typing import List, Dict, Optional, Any

# region CONFIG
# ====================================================================
# API 및 기본 설정
# ====================================================================
API_SERVICE_KEY = "YLVSZUu2cKyViYb7n1tFI5EniFS9WlP4zrkPIaBwhS0MqU7oSrb9T4OUuSki8hnELMXYjAAAFIaqcn7nJqTbbQ=="
CITY_CODE = "37050"  # 경상북도 구미시
CSV_PATH = "bus_arrivals.csv"
LOOP_INTERVAL_SECONDS = 60  # 60초마다 데이터 수집

# 구미시 대표 좌표 (날씨 API용)
WEATHER_NX = 91
WEATHER_NY = 107
# endregion

# region API_FETCHERS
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
    # API는 매시 30분에 생성되므로, 현재 시간이 30분 이전이면 이전 시간대를 사용합니다.
    if now.minute < 30:
        base_time = (now - timedelta(hours=1)).strftime('%H') + "30"
    else:
        base_time = now.strftime('%H') + "30"

    params = {
        'pageNo': '1',
        'numOfRows': '1000',
        'dataType': 'XML',
        'base_date': base_date,
        'base_time': base_time,
        'nx': str(WEATHER_NX),
        'ny': str(WEATHER_NY)
    }
    
    xml_root = await fetch_xml(session, url, params)
    if xml_root is None:
        return None

    weather_info = {}
    
    # 응답 코드 확인
    result_code = xml_root.findtext('.//resultCode')
    if result_code != '00':
        print(f"  - Error: Weather API Error: {xml_root.findtext('.//resultMsg')} (Code: {result_code})")
        return None

    for item in xml_root.findall('.//item'):
        category = item.findtext('category')
        obsr_value = item.findtext('obsrValue')
        
        # 기온(T1H), 습도(REH), 강수형태(PTY), 1시간 강수량(RN1), 하늘상태(SKY)
        if category == 'T1H': weather_info['temp'] = float(obsr_value)
        elif category == 'REH': weather_info['humidity'] = float(obsr_value)
        elif category == 'PTY': weather_info['pty_code'] = int(obsr_value)
        elif category == 'RN1': weather_info['rain_mm_raw'] = obsr_value
        elif category == 'SKY': weather_info['sky_code'] = int(obsr_value)

    return weather_info


async def get_all_stations(session: aiohttp.ClientSession) -> List[Dict[str, str]]:
    """도시의 모든 정류소 목록을 가져옵니다."""
    url = "http://apis.data.go.kr/1613000/BusSttnInfoInqireService/getSttnNoList"
    stations = []
    page_no = 1
    
    while True:
        params = {'cityCode': CITY_CODE, 'pageNo': str(page_no), 'numOfRows': '1000'}
        xml_root = await fetch_xml(session, url, params)
        if xml_root is None:
            break
            
        items = xml_root.findall('.//item')
        if not items:
            break
            
        for item in items:
            stations.append({
                'nodeid': item.findtext('nodeid'),
                'nodenm': item.findtext('nodenm')
            })
        page_no += 1
        
    return stations

async def get_bus_arrivals(session: aiohttp.ClientSession, station_id: str) -> List[Dict[str, Any]]:
    """특정 정류소의 버스 도착 정보를 가져옵니다."""
    url = "http://apis.data.go.kr/1613000/ArvlInfoInqireService/getSttnAcctoArvlPrearngeInfoList"
    params = {'cityCode': CITY_CODE, 'nodeId': station_id, 'numOfRows': '1000'}
    
    xml_root = await fetch_xml(session, url, params)
    if xml_root is None:
        return []

    arrivals = []
    for item in xml_root.findall('.//item'):
        arrtime_text = item.findtext('arrtime')
        arrprevstationcnt_text = item.findtext('arrprevstationcnt')

        # arrtime 또는 arrprevstationcnt가 없는 경우, 해당 데이터를 건너뜁니다.
        if arrtime_text is None or arrprevstationcnt_text is None:
            continue

        arrivals.append({
            'routeid': item.findtext('routeid'),
            'routeno': item.findtext('routeno'),
            'routetp': item.findtext('routetp'),
            'arrprevstationcnt': int(arrprevstationcnt_text),
            'arrtime': int(arrtime_text),
            'vehicletp': item.findtext('vehicletp'),
        })
    return arrivals
# endregion

# region DATA_PROCESSING
# ====================================================================
# 수집 데이터 가공
# ====================================================================
def process_weather(weather_data: Optional[Dict]) -> Dict[str, Any]:
    """날씨 데이터를 CSV 형식에 맞게 가공합니다."""
    if weather_data is None:
        return {'weather': 'Unknown', 'temp': -99.0, 'humidity': -1.0, 'rain_mm': 0.0, 'snow_mm': 0.0}

    processed = {}
    pty = weather_data.get('pty_code', 0)
    sky = weather_data.get('sky_code', 0)

    # 1. 날씨 상태 (weather)
    if pty == 0:  # 강수 없음
        if sky == 1: processed['weather'] = 'Clear'
        elif sky == 3: processed['weather'] = 'Cloudy'
        elif sky == 4: processed['weather'] = 'Overcast'
        else: processed['weather'] = 'Unknown'
    elif pty == 1: processed['weather'] = 'Rain'
    elif pty == 2: processed['weather'] = 'Rain/Snow'
    elif pty == 3: processed['weather'] = 'Snow'
    elif pty == 5: processed['weather'] = 'Drizzle'
    elif pty == 6: processed['weather'] = 'Drizzle/Snow'
    elif pty == 7: processed['weather'] = 'Blowing Snow'
    else: processed['weather'] = 'Unknown'

    # 2. 기온, 습도
    processed['temp'] = weather_data.get('temp', -99.0)
    processed['humidity'] = weather_data.get('humidity', -1.0)
    
    # 3. 강수량 (rain_mm, snow_mm)
    rain_raw = weather_data.get('rain_mm_raw', '0')
    try:
        rain_val = float(rain_raw) if rain_raw != '강수없음' else 0.0
    except (ValueError, TypeError):
        rain_val = 0.0

    processed['rain_mm'] = rain_val if pty in [1, 2, 5, 6] else 0.0
    processed['snow_mm'] = rain_val if pty in [3, 2, 6, 7] else 0.0
    
    return processed

def get_time_slot(hour: int) -> str:
    """시간대에 따른 문자열을 반환합니다."""
    if 5 <= hour < 12: return 'morning'
    if 12 <= hour < 17: return 'afternoon'
    if 17 <= hour < 21: return 'evening'
    return 'night'
# endregion

# region CSV_WRITER
# ====================================================================
# CSV 파일 저장
# ====================================================================
def append_to_csv(data: List[Dict], file_path: str):
    """데이터 리스트를 DataFrame으로 변환하여 CSV 파일에 추가합니다."""
    if not data:
        return
        
    df = pd.DataFrame(data)
    
    # 파일이 존재하고 비어있지 않은 경우, 헤더 없이 추가
    file_exists = os.path.exists(file_path) and os.path.getsize(file_path) > 0
    df.to_csv(file_path, mode='a', header=not file_exists, index=False, encoding='utf-8-sig')
# endregion

# region MAIN_WORKFLOW
# ====================================================================
# 메인 실행 로직
# ====================================================================
async def collect_and_save_data():
    """전체 데이터 수집 및 저장 파이프라인"""
    start_time = time.time()
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 데이터 수집 시작...")
    
    CONCURRENT_REQUESTS = 20
    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)

    async with aiohttp.ClientSession() as session:
        
        async def fetch_arrivals_for_station(station: Dict[str, str]) -> List[Dict[str, Any]]:
            """세마포어를 사용하여 동시 요청을 제어하는 래퍼 함수"""
            async with semaphore:
                # 짧은 지연을 추가하여 서버 부하를 줄입니다.
                await asyncio.sleep(0.05)
                return await get_bus_arrivals(session, station['nodeid'])

        # 1. 날씨 정보 수집 및 가공
        raw_weather = await get_weather_data(session)
        weather_info = process_weather(raw_weather)
        print(f"  - 날씨 정보 수집: {weather_info['weather']}, {weather_info['temp']}°C")

        # 2. 모든 정류소 목록 가져오기
        stations = await get_all_stations(session)
        if not stations:
            print("  - Error: 정류소 목록을 가져오지 못했습니다. 수집을 중단합니다.")
            return
        print(f"  - 전체 정류소 {len(stations)}개 목록 확보.")

        # 3. 각 정류소별 버스 도착 정보 수집 (동시성 제어)
        all_arrivals = []
        now = datetime.now()
        collection_time_iso = now.isoformat()
        current_weekday = now.strftime('%a') # 'Mon', 'Tue', ...
        current_time_slot = get_time_slot(now.hour)

        tasks = [fetch_arrivals_for_station(s) for s in stations]
        results = await asyncio.gather(*tasks)

        for station, arrival_list in zip(stations, results):
            for arrival in arrival_list:
                full_record = {
                    'collection_time': collection_time_iso,
                    'weekday': current_weekday,
                    'time_slot': current_time_slot,
                    **weather_info,
                    'nodeid': station['nodeid'],
                    'nodenm': station['nodenm'],
                    **arrival
                }
                all_arrivals.append(full_record)
    
    # 4. CSV 파일에 저장
    if all_arrivals:
        append_to_csv(all_arrivals, CSV_PATH)
        print(f"  - {len(all_arrivals)}건의 버스 도착 정보를 CSV에 저장했습니다.")
    else:
        print("  - 수집된 버스 도착 정보가 없습니다.")
        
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
# endregion