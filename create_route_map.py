import asyncio
import aiohttp
import xml.etree.ElementTree as ET
import json
import os
from typing import List, Dict, Optional

# ====================================================================
# API 및 기본 설정
# ====================================================================
API_SERVICE_KEY = "YLVSZUu2cKyViYb7n1tFI5EniFS9WlP4zrkPIaBwhS0MqU7oSrb9T4OUuSki8hnELMXYjAAAFIaqcn7nJqTbbQ=="
CITY_CODE = "37050"
TARGET_ROUTE_IDS = ['GMB8020', 'GMB19620', 'GMB96020', 'GMB1020']
OUTPUT_PATH = "data/route_map.json"

async def fetch_xml(session: aiohttp.ClientSession, url: str, params: Dict) -> Optional[ET.Element]:
    """API를 호출하고 XML 응답을 파싱합니다."""
    common_params = {'serviceKey': API_SERVICE_KEY, '_type': 'xml'}
    try:
        async with session.get(url, params={**common_params, **params}) as response:
            if response.status != 200:
                print(f"  - API 오류: 상태 코드 {response.status} (URL: {response.url})")
                return None
            content = await response.text()
            return ET.fromstring(content)
    except Exception as e:
        print(f"  - 요청 중 오류 발생: {e}")
        return None

async def get_stops_for_route(session: aiohttp.ClientSession, route_id: str) -> List[Dict]:
    """특정 노선의 전체 경유 정류장 목록을 가져옵니다."""
    url = "http://apis.data.go.kr/1613000/BusRouteInfoInqireService/getRouteAcctoThrghSttnList"
    params = {'cityCode': CITY_CODE, 'routeId': route_id, 'numOfRows': '1000'}
    xml_root = await fetch_xml(session, url, params)
    if xml_root is None:
        return []

    stops = []
    for item in xml_root.findall('.//item'):
        stops.append({
            'nodeid': item.findtext('nodeid'),
            'nodenm': item.findtext('nodenm'),
            'nodeord': int(item.findtext('nodeord'))
        })
    # nodeord 기준으로 정렬
    stops.sort(key=lambda x: x['nodeord'])
    return stops

async def create_route_map():
    """모든 대상 노선의 정류장 맵을 생성하고 JSON 파일로 저장합니다."""
    print("노선별 전체 정류장 정보 수집을 시작합니다...")
    route_map = {}
    async with aiohttp.ClientSession() as session:
        for route_id in TARGET_ROUTE_IDS:
            print(f"  - 노선 ID '{route_id}' 처리 중...")
            stops = await get_stops_for_route(session, route_id)
            if stops:
                route_map[route_id] = stops
                print(f"    ✓ {len(stops)}개의 정류장 정보 수집 완료.")
            else:
                print(f"    ✗ '{route_id}' 노선의 정류장 정보를 수집하지 못했습니다.")
    
    if not route_map:
        print("수집된 노선 정보가 없어 파일을 생성하지 않습니다.")
        return

    # 'data' 디렉토리 생성
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    
    print(f"\n수집된 노선 정보를 '{OUTPUT_PATH}' 파일로 저장합니다...")
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(route_map, f, ensure_ascii=False, indent=2)
    
    print("노선 맵 생성이 완료되었습니다.")

if __name__ == "__main__":
    asyncio.run(create_route_map())
