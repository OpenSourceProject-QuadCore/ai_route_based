#!/usr/bin/env python3
"""
route_congestion_features.py

1) TAGO 노선 정보(getRouteInfoIem)를 사용해서
   - 우리 쪽 routeid(GMBxxxx) → 노선번호(routenm), 기점/종점 이름을 가져옴.

2) 국토부 정류장 마스터 CSV에서
   - 기점/종점 정류장 이름으로 sttn_id 후보를 찾음.

3) 국토부 노선 마스터 CSV에서
   - (노선번호, 기점 sttn_id, 종점 sttn_id)를 이용하여 rte_id(노선아이디)를 찾음.

4) 찾아낸 rte_id로 RouteCongestionLevel API를 호출해서
   - 노선별 혼잡도(cgst)의 통계값 피처를 생성하고,
   - route_congestion_features.csv로 저장.

※ 이 스크립트는 "정적 피처" 생성용입니다.
   수집 CSV( route_based_bus_data.csv )와는 독립적으로 실행합니다.
"""

import os
import re
import json
import math
from typing import Dict, List, Any, Optional

import requests
import pandas as pd
import xml.etree.ElementTree as ET

# region CONFIG
# ============================================================
# 0. 기본 설정
# ============================================================

TARGET_ROUTE_IDS = ["GMB8020", "GMB19620", "GMB96020", "GMB1020"]

# ▶ TAGO / 국토부 공공데이터포털 키
def get_service_key() -> str:
    key = os.getenv("BUS_API_SERVICE_KEY") or os.getenv("DATA_GO_KR_SERVICE_KEY")
    if not key:
        raise RuntimeError(
            "서비스키를 찾을 수 없습니다. "
            "환경변수 BUS_API_SERVICE_KEY 또는 DATA_GO_KR_SERVICE_KEY 를 설정하세요."
        )
    return key


# ▶ TAGO(실시간/노선정보) 공통 설정
CITY_CODE = "37050"   # 구미시

# ▶ 국토부 통계 API(혼잡도 등) 공통 설정
CTPV_CD = "47"        # 경상북도
SGG_CD = "47190"      # 구미시

# ▶ 로컬 CSV 경로
STOPS_MASTER_CSV = "stops_master_utf8.csv"   # 정류장 마스터 (sttn_id, sttn_nm 등)
ROUTES_MASTER_CSV = "routes_master_utf8.csv" # 노선 마스터 (노선아이디, 노선번호, 기점/종점 sttn_id 등)

# ▶ 출력 파일
ROUTE_MAPPING_JSON = "routeid_to_rte_id_mapping.json"
ROUTE_CONGESTION_CSV = "route_congestion_features.csv"

# ============================================================
# 1. 유틸 - CSV 로딩 (인코딩 자동 처리)
# ============================================================

def load_csv_with_encoding(path: str) -> pd.DataFrame:
    """
    UTF-8 → 실패하면 CP949 순서로 시도해서 CSV를 읽어온다.
    """
    for enc in ("utf-8", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise RuntimeError(f"CSV 파일을 읽을 수 없습니다: {path}")


# ============================================================
# 2. 이름 정규화 (TAGO 정류장명 vs 마스터 CSV 정류장명 매칭용)
# ============================================================

NORMALIZE_REPLACE_TABLE = {
    " ": "",
    "\u3000": "",
    "경운대": "경운대학교",
    "역앞": "역",
}

def normalize_name(name: str) -> str:
    """
    괄호 내용 제거, 공백 제거, 일부 자주 쓰이는 약칭 치환 등.
    - 비교적 헐겁게 맞추고, 나중에 사람이 한 번 눈으로만 체크해도 됨.
    """
    if not isinstance(name, str):
        return ""
    s = name.strip()

    # 괄호(...) 내부 제거
    s = re.sub(r"\(.*?\)", "", s)

    # 치환 테이블 적용
    for src, dst in NORMALIZE_REPLACE_TABLE.items():
        s = s.replace(src, dst)

    # 전각/특수 공백 제거
    s = re.sub(r"\s+", "", s)
    return s


# ============================================================
# 3. TAGO 노선정보 API: routeId(GMBxxxx) → (routenm, 기점/종점명)
# ============================================================

def fetch_route_info_from_tago(route_id: str) -> Dict[str, Any]:
    """
    TAGO BusRouteInfoInqireService.getRouteInfoIem 호출.
    - cityCode + routeId 로 노선 기본정보 조회.
    """
    service_key = get_service_key()
    url = "http://apis.data.go.kr/1613000/BusRouteInfoInqireService/getRouteInfoIem"
    params = {
        "serviceKey": service_key,
        "_type": "xml",
        "cityCode": CITY_CODE,
        "routeId": route_id,
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)

    # 일반적인 TAGO 응답 구조: <body><items><item>...</item></items></body>
    item = root.find(".//item")
    if item is None:
        raise RuntimeError(f"TAGO 노선정보를 찾지 못했습니다. routeId={route_id}")

    def tx(tag: str) -> Optional[str]:
        elem = item.find(tag)
        return elem.text.strip() if elem is not None and elem.text else None

    info = {
        "routeid": route_id,
        "routenm": tx("routeno"),           # 노선번호(예: 960, 10 등)
        "startnodenm": tx("startnodenm"),   # 기점 정류장 이름
        "endnodenm": tx("endnodenm"),       # 종점 정류장 이름
    }
    return info


def build_route_info_table(route_ids: List[str]) -> pd.DataFrame:
    """
    여러 routeId(GMBxxx)에 대해 TAGO 노선정보를 한 번에 가져와
    DataFrame으로 정리한다.
    """
    rows = []
    for rid in route_ids:
        try:
            info = fetch_route_info_from_tago(rid)
            print(f"[TAGO] routeId={rid} → routeno={info['routenm']}, "
                  f"{info['startnodenm']} → {info['endnodenm']}")
            rows.append(info)
        except Exception as e:
            print(f"[TAGO] routeId={rid} 조회 실패: {e}")
    return pd.DataFrame(rows)


# ============================================================
# 4. 정류장 CSV에서 sttn_id 찾기
# ============================================================

def find_sttn_ids_for_name(
    stops_df: pd.DataFrame,
    name: str
) -> List[str]:
    """
    정류장 마스터 CSV에서 정류장명(name)에 해당하는 sttn_id 후보 리스트를 찾는다.
    - 이름 정규화 후 비교.
    """
    norm_target = normalize_name(name)
    if not norm_target:
        return []

    if "_norm" not in stops_df.columns:
        # 내부 캐시용 컬럼 추가
        stops_df["_norm"] = stops_df["sttn_nm"].astype(str).map(normalize_name)

    mask = stops_df["_norm"] == norm_target
    candidates = stops_df.loc[mask, "sttn_id"].astype(str).unique().tolist()

    return candidates


# ============================================================
# 5. 노선 CSV에서 rte_id 찾기
# ============================================================

def build_routeid_to_rte_id_mapping(
    route_info_df: pd.DataFrame,
    stops_df: pd.DataFrame,   # <- 이제 안 쓸 거지만, 호출 시그니처 유지용
    routes_df: pd.DataFrame,
) -> Dict[str, str]:
    """
    TAGO 노선정보(routeId → routeno, 기점/종점명)와
    노선 마스터 CSV(routes_master)를 이용해서

        우리 시스템의 routeid(GMBxxxx) → rte_id(노선아이디)

    매핑을 만든다.

    ⭐ 여기서는 더 이상 sttn_id(정류장ID)를 사용하지 않고,
       '노선번호 + 기점/종점 정류장 명'만으로 매칭한다.
    """

    # 노선 마스터 CSV 컬럼명 (네가 준 헤더 기준)
    COL_RTE_ID = "노선아이디"
    COL_ROUTE_NO = "노선번호"
    COL_START_NAME = "기점 정류장 명"
    COL_END_NAME = "종점 정류장 명"

    missing_cols = [
        c for c in [COL_RTE_ID, COL_ROUTE_NO, COL_START_NAME, COL_END_NAME]
        if c not in routes_df.columns
    ]
    if missing_cols:
        raise RuntimeError(
            f"노선 마스터 CSV에 필요한 컬럼이 없습니다: {missing_cols}. "
            f"현재 컬럼들: {list(routes_df.columns)}"
        )

    # 노선 CSV 쪽 이름도 정규화해서 비교하기 위해 _norm 컬럼 미리 만들어둠
    routes_df = routes_df.copy()
    routes_df["_start_norm"] = routes_df[COL_START_NAME].astype(str).map(normalize_name)
    routes_df["_end_norm"] = routes_df[COL_END_NAME].astype(str).map(normalize_name)

    mapping: Dict[str, str] = {}

    for _, row in route_info_df.iterrows():
        routeid = row["routeid"]
        routeno = str(row["routenm"]).strip() if pd.notnull(row["routenm"]) else None
        start_name = row["startnodenm"]
        end_name = row["endnodenm"]

        if not routeno or not start_name or not end_name:
            print(f"[매핑 건너뜀] routeId={routeid} (routeno/start/end 이름 부족)")
            continue

        start_norm = normalize_name(start_name)
        end_norm = normalize_name(end_name)

        # 1) 노선번호(노선번호 == routeno)로 1차 필터
        cand = routes_df[routes_df[COL_ROUTE_NO].astype(str) == routeno].copy()

        if cand.empty:
            print(f"[경고] routeId={routeid} routeno={routeno} → "
                  f"노선번호가 {routeno}인 행을 노선 CSV에서 찾지 못했습니다.")
            continue

        # 2) 기점/종점 정류장 명(정규화)까지 동시에 맞추기
        mask = (cand["_start_norm"] == start_norm) & (cand["_end_norm"] == end_norm)
        cand2 = cand[mask]

        if cand2.empty:
            # 기점/종점 완전 일치는 안 나와도,
            # 그래도 노선번호는 맞는 후보가 여러 개일 수 있음 → 첫 번째라도 사용하자 (로그 남기고)
            print(f"[주의] routeId={routeid} routeno={routeno} "
                  f"({start_name}→{end_name})와 기점/종점명이 완전히 일치하는 행을 찾지 못했습니다. "
                  f"노선번호 {routeno} 후보 중 첫 row를 사용합니다.")
            cand2 = cand

        if len(cand2) > 1:
            print(f"[주의] routeId={routeid} routeno={routeno} → "
                  f"후보 rte_id가 {len(cand2)}개입니다. 첫 번째만 사용합니다.")

        rte_id = str(cand2.iloc[0][COL_RTE_ID])
        mapping[routeid] = rte_id

        print(f"[매핑 성공] routeId={routeid} routeno={routeno} "
              f"({start_name}→{end_name}) → rte_id={rte_id}")

    return mapping


# ============================================================
# 6. RouteCongestionLevel API 호출 (페이징 처리 포함)
# ============================================================

def fetch_route_congestion_items(
    rte_id: str,
    opr_ymd: str,
    ctpv_cd: str = CTPV_CD,
    sgg_cd: str = SGG_CD,
) -> List[Dict[str, Any]]:
    service_key = get_service_key()
    base_url = "https://apis.data.go.kr/1613000/RouteCongestionLevel/getRouteCongestionLevel"

    all_items: List[Dict[str, Any]] = []
    page_no = 1
    num_of_rows = 100  # 한 페이지 최대

    while True:
        params = {
            "serviceKey": service_key,
            "pageNo": page_no,
            "numOfRows": num_of_rows,
            "opr_ymd": opr_ymd,
            "ctpv_cd": ctpv_cd,
            "sgg_cd": sgg_cd,
            "rte_id": rte_id,
            "dataType": "JSON",
        }
        resp = requests.get(base_url, params=params, timeout=10)
        if resp.status_code != 200:
            raise RuntimeError(
                f"[혼잡도 API 오류] status={resp.status_code}, body={resp.text[:200]}"
            )

        data = resp.json()

        # ✅ 대소문자 모두 대응: Response / response
        root = data.get("response") or data.get("Response") or data

        body = root.get("body", {})
        items = body.get("items", {}).get("item", [])
        if isinstance(items, dict):
            items = [items]

        # totalCount가 없는 경우도 대비해서 len(items)로 fallback
        total_count_raw = body.get("totalCount")
        try:
            total_count = int(total_count_raw)
        except (TypeError, ValueError):
            total_count = len(items)

        all_items.extend(items)

        print(
            f"[혼잡도] rte_id={rte_id}, page={page_no}, "
            f"rows={len(items)}, 누적={len(all_items)}/{total_count}"
        )

        if len(all_items) >= total_count or len(items) == 0:
            break

        page_no += 1

    return all_items



# ============================================================
# 7. 혼잡도 피처 집계 (노선 단위)
# ============================================================

def compute_route_congestion_features(
    rte_id: str,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    단일 노선(rte_id)의 혼잡도 raw item 리스트에서
    간단한 통계 피처를 계산한다.

    예시 피처:
        - route_cgst_mean: cgst 전체 평균
        - route_cgst_max:  cgst 최대값
        - route_cgst_std:  cgst 표준편차
    """
    if not items:
        return {
            "rte_id": rte_id,
            "route_cgst_mean": math.nan,
            "route_cgst_max": math.nan,
            "route_cgst_std": math.nan,
        }

    df = pd.DataFrame(items)
    # cgst는 문자열일 수 있으니 float로 변환
    df["cgst"] = pd.to_numeric(df["cgst"], errors="coerce")

    cgst_series = df["cgst"].dropna()
    if cgst_series.empty:
        return {
            "rte_id": rte_id,
            "route_cgst_mean": math.nan,
            "route_cgst_max": math.nan,
            "route_cgst_std": math.nan,
        }

    return {
        "rte_id": rte_id,
        "route_cgst_mean": float(cgst_series.mean()),
        "route_cgst_max": float(cgst_series.max()),
        "route_cgst_std": float(cgst_series.std(ddof=0)),
    }


# ============================================================
# 8. 메인 파이프라인
# ============================================================

def main():
    # 1) TAGO 노선정보 가져오기
    print("=== 1) TAGO 노선정보 조회 ===")
    route_info_df = build_route_info_table(TARGET_ROUTE_IDS)
    if route_info_df.empty:
        print("TAGO 노선정보를 하나도 가져오지 못했습니다. 설정을 확인하세요.")
        return

    # 2) 정류장 / 노선 마스터 CSV 로딩
    print("\n=== 2) 정류장/노선 마스터 CSV 로딩 ===")
    stops_df = load_csv_with_encoding(STOPS_MASTER_CSV)
    routes_df = load_csv_with_encoding(ROUTES_MASTER_CSV)
    print(f"- 정류장 마스터: {len(stops_df):,} rows")
    print(f"- 노선 마스터: {len(routes_df):,} rows")
    
    # === 정류장 마스터 컬럼명 정규화 ===
    # sttn_id, sttn_nm 컬럼이 없으면 비슷한 이름을 찾아서 맞춰줌
    stop_cols = list(stops_df.columns)

    # sttn_id 매핑
    if "sttn_id" not in stop_cols:
        for cand in ["정류장ID", "정류소ID", "정류장아이디", "sttnid"]:
            if cand in stop_cols:
                stops_df = stops_df.rename(columns={cand: "sttn_id"})
                break

    # sttn_nm 매핑
    if "sttn_nm" not in stop_cols:
        for cand in ["정류장명", "정류소명", "정류장 명", "정류소 명", "sttnnm"]:
            if cand in stop_cols:
                stops_df = stops_df.rename(columns={cand: "sttn_nm"})
                break

    # 그래도 없으면 에러 한 번 내주기
    for required in ["sttn_id", "sttn_nm"]:
        if required not in stops_df.columns:
            raise RuntimeError(
                f"정류장 마스터 CSV에 '{required}'에 해당하는 컬럼을 찾지 못했습니다. "
                f"현재 컬럼들: {list(stops_df.columns)}"
            )


    # 3) routeid(GMBxxxx) → rte_id 매핑 구축
    print("\n=== 3) routeid → rte_id 매핑 생성 ===")
    routeid_to_rte_id = build_routeid_to_rte_id_mapping(route_info_df, stops_df, routes_df)

    # 매핑 저장 (디버깅/재사용용)
    with open(ROUTE_MAPPING_JSON, "w", encoding="utf-8") as f:
        json.dump(routeid_to_rte_id, f, ensure_ascii=False, indent=2)
    print(f"\n✓ routeid_to_rte_id 매핑 저장 완료: {ROUTE_MAPPING_JSON}")

    # 4) 혼잡도 API 호출 및 피처 집계
    print("\n=== 4) 노선별 혼잡도 피처 계산 ===")
    opr_ymd = "20251001"

    feature_rows: List[Dict[str, Any]] = []
    for routeid, rte_id in routeid_to_rte_id.items():
        try:
            items = fetch_route_congestion_items(rte_id=rte_id, opr_ymd=opr_ymd)
            feat = compute_route_congestion_features(rte_id, items)
            feat["routeid"] = routeid  # 우리 시스템의 routeid도 같이 기록
            feature_rows.append(feat)
        except Exception as e:
            print(f"[경고] routeId={routeid}, rte_id={rte_id} 혼잡도 계산 실패: {e}")

    if not feature_rows:
        print("혼잡도 피처를 생성하지 못했습니다.")
        return

    feat_df = pd.DataFrame(feature_rows)
    feat_df.to_csv(ROUTE_CONGESTION_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✓ 노선별 혼잡도 피처 저장 완료: {ROUTE_CONGESTION_CSV}")
    print(feat_df)


if __name__ == "__main__":
    main()
