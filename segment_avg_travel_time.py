#!/usr/bin/env python3
"""
국토부 '평균통행시간' OpenAPI 연동 + 캐싱 + 피처 병합 유틸리티

- API: getDailyAverageTravelTime
- 캐싱: data/avg_travel_time_cache/*.json
- 서비스키: 환경변수에서 읽음 (코드에 직접 넣지 않음)

※ 주의
이 API는 문서상 '지역단위 일일 평균 통행시간'을 제공하는 형태라,
구간(정류장→정류장)까지 바로 매핑되지는 않을 수 있음.
그래서 우선은 "구미시 전체 평균 통행시간" 같은 area-level 피처로 사용하는 예시를 작성하고,
추후 스키마를 확인해서 segment 단위로 확장할 수 있게 설계해 둠.
"""

import os
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import pandas as pd

import aiohttp
import asyncio
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------

BASE_URL = "http://apis.data.go.kr/1613000/AverageTravelTime/getDailyAverageTravelTime"

# 경북(47) / 구미시(47190)
DEFAULT_CTPV_CD = "47"
DEFAULT_SGG_CD = "47190"

CACHE_DIR = "data/avg_travel_time_cache"

# 프로젝트에서 사용하는 노선 ID들 (버스 수집 스크립트와 통일)
DEFAULT_ROUTE_IDS = ["GMB8020", "GMB19620", "GMB96020", "GMB1020"]


# ---------------------------------------------------------------------
# 환경변수에서 서비스키 읽기
# ---------------------------------------------------------------------

def get_service_key() -> str:
    """
    공공데이터포털 서비스키를 환경변수에서 읽어온다.
    우선순위:
        1) BUS_API_SERVICE_KEY
        2) DATA_GO_KR_SERVICE_KEY
    둘 다 없으면 에러 발생.
    """
    key = os.getenv("BUS_API_SERVICE_KEY") or os.getenv("DATA_GO_KR_SERVICE_KEY")
    if not key:
        raise RuntimeError(
            "공공데이터포털 서비스키를 찾을 수 없습니다. "
            "환경변수 BUS_API_SERVICE_KEY 또는 DATA_GO_KR_SERVICE_KEY 를 설정해주세요."
        )
    return key


# ---------------------------------------------------------------------
# API 호출 & XML 파싱
# ---------------------------------------------------------------------

async def fetch_daily_average_travel_time_xml(
    session: aiohttp.ClientSession,
    opr_ymd: str,
    ctpv_cd: str = DEFAULT_CTPV_CD,
    sgg_cd: str = DEFAULT_SGG_CD,
) -> List[Dict[str, Any]]:
    """
    국토부 평균통행시간_일별 조회 API를 호출하고, <item> 리스트를 dict 형태로 반환.

    ※ 응답 스키마는 Swagger에서 확인 필요.
    여기서는 각 <item>의 모든 자식 태그를 그대로 dict로 변환해서 저장한다.
    실제로 어떤 필드가 '평균 통행시간(초/분)'인지 확인한 뒤,
    학습 시점에 value_field 이름만 바꿔주면 된다.
    """
    service_key = get_service_key()
    params = {
        "serviceKey": service_key,
        "pageNo": "1",
        "numOfRows": "1000",
        "opr_ymd": opr_ymd,
        "ctpv_cd": ctpv_cd,
        "sgg_cd": sgg_cd,
        "dataType": "XML",
    }

    async with session.get(BASE_URL, params=params) as resp:
        if resp.status != 200:
            text = await resp.text()
            raise RuntimeError(
                f"[AverageTravelTime API 오류] status={resp.status}, body={text[:200]}"
            )
        text = await resp.text()
        root = ET.fromstring(text)

    # resultCode 체크 (일반적인 공공데이터포털 패턴)
    result_code = root.findtext(".//resultCode")
    if result_code and result_code != "00":
        result_msg = root.findtext(".//resultMsg")
        raise RuntimeError(
            f"[AverageTravelTime API 실패] resultCode={result_code}, resultMsg={result_msg}"
        )

    items: List[Dict[str, Any]] = []
    for item in root.findall(".//item"):
        record: Dict[str, Any] = {}
        for child in item:
            # 태그 이름(child.tag)과 텍스트(child.text)를 그대로 dict로 저장
            record[child.tag] = (child.text or "").strip()
        items.append(record)

    return items


async def fetch_daily_average_travel_time(
    opr_ymd: str,
    ctpv_cd: str = DEFAULT_CTPV_CD,
    sgg_cd: str = DEFAULT_SGG_CD,
) -> List[Dict[str, Any]]:
    """
    aiohttp 세션을 열고, 실제로 API를 한 번 호출하는 헬퍼 함수.
    """
    async with aiohttp.ClientSession() as session:
        return await fetch_daily_average_travel_time_xml(
            session=session,
            opr_ymd=opr_ymd,
            ctpv_cd=ctpv_cd,
            sgg_cd=sgg_cd,
        )


# ---------------------------------------------------------------------
# 캐싱 유틸
# ---------------------------------------------------------------------

def get_default_opr_ymd_for_yesterday() -> str:
    """
    '최근 1일' 기준으로 어제 날짜를 yyyymmdd 문자열로 반환.
    """
    yesterday = datetime.now() - timedelta(days=1)
    return yesterday.strftime("%Y%m%d")


def get_cache_path(opr_ymd: str) -> str:
    """
    날짜 기준 캐시 파일 경로 반환.
    예: data/avg_travel_time_cache/avg_travel_time_20251122.json
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"avg_travel_time_{opr_ymd}.json")


def load_cached_daily_avg_travel_time(opr_ymd: str) -> Optional[List[Dict[str, Any]]]:
    """
    캐시 파일이 있으면 로드해서 'items' 리스트를 반환, 없으면 None.
    """
    cache_path = get_cache_path(opr_ymd)
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # 캐시된 JSON에 'items' 키가 있는지 확인하고 해당 리스트를 반환
            if isinstance(data, dict) and "items" in data:
                return data["items"]
            # 호환성: 예전 포맷으로 리스트만 저장된 경우
            elif isinstance(data, list):
                return data
            else:
                return None
    except (json.JSONDecodeError, IOError):
        # 파일이 깨졌거나 읽을 수 없는 경우
        return None


def save_cached_daily_avg_travel_time(opr_ymd: str, items: List[Dict[str, Any]]) -> None:
    """
    API 응답 item 리스트를 캐시 JSON으로 저장.
    """
    cache_path = get_cache_path(opr_ymd)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "opr_ymd": opr_ymd,
                "items": items,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"✓ 평균통행시간 캐시 저장 완료: {cache_path}")


async def get_daily_avg_travel_time_with_cache(
    opr_ymd: Optional[str] = None,
) -> Dict[str, Any]:
    """
    캐시를 고려하여 일별 평균통행시간 데이터를 가져온다. (비동기)

    반환 형태:
    {
        "opr_ymd": "20251122",
        "items": [ {...}, {...}, ... ]
    }
    """
    if opr_ymd is None:
        opr_ymd = get_default_opr_ymd_for_yesterday()

    cached = load_cached_daily_avg_travel_time(opr_ymd)
    if cached is not None:
        print(f"✓ 캐시 사용: {get_cache_path(opr_ymd)}")
        return {"opr_ymd": opr_ymd, "items": cached}

    print(f"※ 캐시 없음, API 호출: opr_ymd={opr_ymd}")
    items: List[Dict[str, Any]] = await fetch_daily_average_travel_time(
        opr_ymd=opr_ymd
    )
    save_cached_daily_avg_travel_time(opr_ymd, items)
    return {"opr_ymd": opr_ymd, "items": items}


# ---------------------------------------------------------------------
# 피처 병합 (간단 버전: area-level 평균값으로만 사용)
# ---------------------------------------------------------------------

def compute_global_average_travel_time(
    items: List[Dict[str, Any]],
    value_field_candidates: Optional[List[str]] = None,
) -> Optional[float]:
    """
    API 응답 item들에서 '평균 통행시간'으로 보이는 필드를 찾아서 전체 평균을 계산한다.

    - value_field_candidates: 평균값 후보 필드 이름 리스트
      (예: ["avgTrvlTm", "avrgTrvlTime", "tot_trvl_tm"] 등)
    - 실제 필드명을 Swagger / 응답 예제로 확인한 뒤 여기 리스트에 추가하면 됨.

    반환:
        전부 float 변환 가능한 값이면 전체 평균 (float),
        적절한 필드가 없으면 None
    """
    if not items:
        return None

    if value_field_candidates is None:
        # 여기서는 추측 가능한 필드 이름 후보만 넣어둠.
        value_field_candidates = [
            "avgTrvlTm",
            "avg_trvl_tm",
            "avrgTrvlTime",
            "avrg_travel_time",
        ]

    # 어떤 후보 필드가 실제로 존재하는지부터 확인
    available_fields = set()
    for it in items:
        available_fields.update(it.keys())

    chosen_field = None
    for cand in value_field_candidates:
        if cand in available_fields:
            chosen_field = cand
            break

    if not chosen_field:
        print(
            f"[경고] 평균 통행시간 필드를 찾지 못했습니다. "
            f"응답 필드들: {sorted(list(available_fields))}"
        )
        return None

    values = []
    for it in items:
        v = it.get(chosen_field)
        if v is None or v == "":
            continue
        try:
            values.append(float(v))
        except ValueError:
            continue

    if not values:
        return None

    avg_value = float(sum(values) / len(values))
    print(f"✓ {chosen_field} 기준 전체 평균 통행시간: {avg_value:.3f}")
    return avg_value


def add_area_avg_travel_time_feature(
    df: pd.DataFrame,
    daily_avg_data: Dict[str, Any],
    column_name: str = "area_avg_travel_time",
) -> pd.DataFrame:
    """
    전처리된 학습 데이터프레임(df)에
    '구미시 전체 평균 통행시간' 같은 area-level 피처를 하나 추가하는 예시.

    - 일단은 모든 row에 동일 값이 들어가지만,
      나중에 API 스키마를 보고 시간대/구역별로 세분화할 수 있음.
    """
    items = daily_avg_data.get("items", [])
    avg_value = compute_global_average_travel_time(items)

    df = df.copy()
    if avg_value is None:
        # 값이 없으면 0으로 채우거나 NaN으로 두는 등 선택 가능
        df[column_name] = 0.0
        print(f"[주의] area_avg_travel_time을 계산하지 못해 0.0으로 채웠습니다.")
    else:
        df[column_name] = float(avg_value)
        print(f"✓ '{column_name}' 컬럼 추가 완료 (모든 row에 {avg_value:.3f} 값 사용)")

    return df


# ---------------------------------------------------------------------
# 단독 실행 예시
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # 1. 어제 날짜 기준으로 API 호출 + 캐싱
    info = get_daily_avg_travel_time_with_cache()
    print(f"opr_ymd={info['opr_ymd']}, items={len(info['items'])}개")

    # 2. 평균값 계산 테스트
    avg = compute_global_average_travel_time(info["items"])
    print(f"전역 평균 통행시간: {avg}")
