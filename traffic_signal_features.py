#!/usr/bin/env python3
"""
traffic_signal_features.py

1) TAGO 정류장 목록(getSttnNoList)에서 nodeid별 좌표를 가져오고,
2) 구미시 신호등 CSV(경상북도_구미시_신호등_20250818.csv)와 거리 계산해서
   정류장 단위 신호등 피처 생성
3) route_map.json(TAGO 노선별 정류장 시퀀스)을 이용해서
   정류장 구간(from_nodeid -> to_nodeid) 단위 신호등 피처 생성

출력:
- node_signal_features.csv      (nodeid 단위)
- segment_signal_features.csv   (routeid + from_nodeid + to_nodeid 단위)
"""

import os
import json
import math
import re
import requests
import pandas as pd
from typing import Tuple, List, Dict

# ================== 설정 ==================

CITY_CODE = "37050"  # 구미시
TAGO_STOP_API = "https://apis.data.go.kr/1613000/BusSttnInfoInqireService/getSttnNoList"

ROUTE_MAP_JSON = "data/route_map.json"  # create_route_map.py 결과물 
SIGNAL_CSV = "data/경상북도_구미시_신호등_20250818.csv"

NODE_SIGNAL_OUTPUT = "data/node_signal_features.csv"
SEGMENT_SIGNAL_OUTPUT = "data/segment_signal_features.csv"

# 신호등 근접 판단 반경 (미터)
RADIUS_LIST = [50, 100]


# ================== 공통 유틸 ==================

def get_service_key() -> str:
    key = os.getenv("BUS_API_SERVICE_KEY") or os.getenv("DATA_GO_KR_SERVICE_KEY")
    if not key:
        raise RuntimeError(
            "환경변수 BUS_API_SERVICE_KEY 또는 DATA_GO_KR_SERVICE_KEY 를 설정하세요."
        )
    return key


def haversine(lat1, lon1, lat2, lon2) -> float:
    """
    위도/경도 두 점 사이 거리(m) 계산
    """
    R = 6371000  # 지구 반지름 (m)
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + \
        math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


# ================== 1. TAGO 정류장 좌표 ==================

def fetch_tago_stops() -> pd.DataFrame:
    """
    TAGO getSttnNoList API에서 구미시 전체 정류장 목록을 받아
    nodeid, nodenm, lat, lng DataFrame으로 반환.
    """
    service_key = get_service_key()
    all_rows = []
    page_no = 1
    num_of_rows = 1000

    while True:
        params = {
            "serviceKey": service_key,
            "_type": "xml",
            "cityCode": CITY_CODE,
            "pageNo": page_no,
            "numOfRows": num_of_rows,
        }
        resp = requests.get(TAGO_STOP_API, params=params, timeout=10)
        resp.raise_for_status()

        import xml.etree.ElementTree as ET
        root = ET.fromstring(resp.text)
        items = root.findall(".//item")
        if not items:
            break

        for it in items:
            row = {
                "nodeid": it.findtext("nodeid"),
                "nodeno": it.findtext("nodeno"),
                "nodenm": it.findtext("nodenm"),
                "lat": float(it.findtext("gpslati") or 0.0),
                "lng": float(it.findtext("gpslong") or 0.0),
            }
            all_rows.append(row)

        print(f"[TAGO] page {page_no} → {len(items)}개 수신 (누적 {len(all_rows)}개)")
        if len(items) < num_of_rows:
            break
        page_no += 1

    df = pd.DataFrame(all_rows)
    df = df.dropna(subset=["lat", "lng"])
    print(f"[TAGO] 최종 정류장 수: {len(df):,}개")
    return df


# ================== 2. 신호등 CSV 로드 ==================

def load_signals(csv_path: str) -> pd.DataFrame:
    """
    구미시 신호등 CSV 로드.
    컬럼명은 파일에 따라 다를 수 있으므로, 위도/경도 후보 이름들을 탐색해서 lat/lng로 정규화.
    """
    df = pd.read_csv(csv_path)
    cols = list(df.columns)

    # 위도 후보
    lat_col = None
    for cand in ["위도", "Y좌표", "LAT", "lat", "y"]:
        if cand in cols:
            lat_col = cand
            break

    # 경도 후보
    lng_col = None
    for cand in ["경도", "X좌표", "LON", "lon", "lng", "x"]:
        if cand in cols:
            lng_col = cand
            break

    if not lat_col or not lng_col:
        raise RuntimeError(
            f"신호등 CSV에서 위도/경도 컬럼을 찾지 못했습니다. 현재 컬럼: {cols}"
        )

    df["lat"] = pd.to_numeric(df[lat_col], errors="coerce")
    df["lng"] = pd.to_numeric(df[lng_col], errors="coerce")
    df = df.dropna(subset=["lat", "lng"])

    print(f"[신호등] 유효 좌표가 있는 신호등 수: {len(df):,}개")
    return df[["lat", "lng"]]


# ================== 3. nodeid 단위 신호등 피처 ==================

def build_node_signal_features(tago_stops: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    """
    각 정류장(nodeid)별로:
      - 가장 가까운 신호등까지 거리(min_dist_m)
      - 반경 RADIUS_LIST 내 신호등 개수
      - has_signal_{radius}m (0/1)
    를 계산.
    """
    sig_lats = signals["lat"].values
    sig_lngs = signals["lng"].values

    rows = []
    for idx, stop in tago_stops.iterrows():
        lat_s = stop["lat"]
        lng_s = stop["lng"]

        # 모든 신호등과의 거리 벡터 (비효율이지만 개수 크지 않으면 괜찮음)
        dists = [
            haversine(lat_s, lng_s, sig_lats[i], sig_lngs[i])
            for i in range(len(sig_lats))
        ]
        if dists:
            min_dist = min(dists)
        else:
            min_dist = float("inf")

        row = {
            "nodeid": stop["nodeid"],
            "nodenm": stop["nodenm"],
            "stop_lat": lat_s,
            "stop_lng": lng_s,
            "signal_min_dist_m": float(min_dist),
        }

        for r in RADIUS_LIST:
            cnt = sum(1 for d in dists if d <= r)
            row[f"signal_cnt_{r}m"] = int(cnt)
            row[f"has_signal_{r}m"] = int(cnt > 0)

        rows.append(row)

    node_feat = pd.DataFrame(rows)
    print(f"[정류장 피처] 생성 완료: {len(node_feat):,}개 정류장")
    return node_feat


# ================== 4. route_map.json 기반 구간 피처 ==================

def build_segment_signal_features(node_feat: pd.DataFrame) -> pd.DataFrame:
    """
    route_map.json을 읽어서
    각 노선 routeid의 (nodeord i -> nodeord i+1) 구간 단위 신호등 피처 생성.

    from_nodeid 기준으로 조인하면 되도록:
    - routeid
    - from_nodeid
    - to_nodeid
    - seg_has_signal_50m, seg_signal_min_dist_avg 등
    """
    if not os.path.exists(ROUTE_MAP_JSON):
        raise FileNotFoundError(f"{ROUTE_MAP_JSON} 파일을 찾을 수 없습니다. 먼저 create_route_map.py를 실행하세요.")

    with open(ROUTE_MAP_JSON, "r", encoding="utf-8") as f:
        route_map = json.load(f)

    # nodeid → 피처 lookup
    node_feat_idx = node_feat.set_index("nodeid")

    rows = []
    for routeid, stops in route_map.items():
        # stops: [{nodeid, nodenm, nodeord}, ...]
        stops_sorted = sorted(stops, key=lambda s: s["nodeord"])
        for i in range(len(stops_sorted) - 1):
            cur = stops_sorted[i]
            nxt = stops_sorted[i + 1]
            n1 = cur["nodeid"]
            n2 = nxt["nodeid"]

            # 기본값
            seg = {
                "routeid": routeid,
                "from_nodeid": n1,
                "to_nodeid": n2,
                "from_nodenm": cur.get("nodenm"),
                "to_nodenm": nxt.get("nodenm"),
            }

            # from/to 정류장 신호 피처 가져오기
            f1 = node_feat_idx.loc[n1] if n1 in node_feat_idx.index else None
            f2 = node_feat_idx.loc[n2] if n2 in node_feat_idx.index else None

            # 최소 거리 평균
            d1 = float(f1["signal_min_dist_m"]) if f1 is not None else float("nan")
            d2 = float(f2["signal_min_dist_m"]) if f2 is not None else float("nan")
            if math.isnan(d1) and math.isnan(d2):
                seg["seg_signal_min_dist_avg"] = float("nan")
            elif math.isnan(d1):
                seg["seg_signal_min_dist_avg"] = d2
            elif math.isnan(d2):
                seg["seg_signal_min_dist_avg"] = d1
            else:
                seg["seg_signal_min_dist_avg"] = (d1 + d2) / 2.0

            # 반경별 has_signal, cnt 합치기
            for r in RADIUS_LIST:
                c1 = int(f1[f"signal_cnt_{r}m"]) if f1 is not None else 0
                c2 = int(f2[f"signal_cnt_{r}m"]) if f2 is not None else 0
                seg[f"seg_signal_cnt_{r}m"] = c1 + c2
                seg[f"seg_has_signal_{r}m"] = int((c1 + c2) > 0)

            rows.append(seg)

    seg_df = pd.DataFrame(rows)
    print(f"[구간 피처] 생성 완료: {len(seg_df):,}개 구간")
    return seg_df


# ================== 메인 ==================

def main():
    print("=== 1) TAGO 정류장 좌표 수집 ===")
    tago_stops = fetch_tago_stops()

    print("\n=== 2) 신호등 CSV 로드 ===")
    signals = load_signals(SIGNAL_CSV)

    print("\n=== 3) 정류장 단위 신호등 피처 생성 ===")
    node_feat = build_node_signal_features(tago_stops, signals)
    node_feat.to_csv(NODE_SIGNAL_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"- 저장: {NODE_SIGNAL_OUTPUT}")

    print("\n=== 4) 노선 구간 단위 신호등 피처 생성 ===")
    seg_feat = build_segment_signal_features(node_feat)
    seg_feat.to_csv(SEGMENT_SIGNAL_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"- 저장: {SEGMENT_SIGNAL_OUTPUT}")

    print("\n완료!")


if __name__ == "__main__":
    main()
