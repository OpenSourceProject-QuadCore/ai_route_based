from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import asyncio
from datetime import datetime
import uvicorn

from bus_tracker import BusTracker
from bus_predictor import BusArrivalPredictor

app = FastAPI(title="구미 버스 실시간 추적 API (노선 기반)")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 글로벌 객체 ---
tracker: Optional[BusTracker] = None
predictor: Optional[BusArrivalPredictor] = None

# --- Pydantic 모델 (데이터 스키마) ---

# POST /api/bus-arrival/batch 요청 본문 모델
class BusLocationData(BaseModel):
    collection_time: str
    weekday: str
    time_slot: str
    weather: str
    temp: float
    humidity: float
    rain_mm: float
    snow_mm: float
    routeid: str
    routenm: str
    vehicleno: str
    nodeid: str
    nodenm: str
    nodeord: int

# GET /api/buses 응답 모델
class BusInfoResponse(BaseModel):
    vehicleno: str = Field(..., description="버스 차량번호 (고유 ID)")
    routeid: str
    routenm: str
    current_nodeid: str = Field(..., description="현재 위치 정류장 ID")
    current_nodenm: str = Field(..., description="현재 위치 정류장 이름")
    current_nodeord: int = Field(..., description="현재 위치 정류장 순서")
    status: str = Field(..., description="상태 (active: 실시간, predicted: 예측)")
    last_update: str
    predicted_next_stop_nodeid: Optional[str] = Field(None, description="예측 모드 시, 도착 예상 다음 정류장 ID")
    remaining_time_to_next_stop: Optional[int] = Field(None, description="예측 모드 시, 다음 정류장까지 남은 시간(초)")

# --- 서버 생명주기 이벤트 ---

@app.on_event("startup")
async def startup_event():
    """서버 시작 시 모델 로드 및 BusTracker 초기화"""
    global tracker, predictor
    print("=== 서버 초기화 시작 ===")
    
    try:
        predictor = BusArrivalPredictor().load("models/bus_predictor.pkl")
        print("✓ 예측 모델 로드 성공")
    except Exception as e:
        print(f"⚠ 모델 로드 실패: {e}. 예측 기능 없이 실행됩니다.")
        predictor = None

    tracker = await BusTracker.create(predictor=predictor)
    print("✓ BusTracker 초기화 완료")
    
    asyncio.create_task(background_task_loop())
    print("✓ 백그라운드 작업 시작")
    print("=== 초기화 완료 ===")

async def background_task_loop():
    """백그라운드에서 주기적으로 버스 상태를 업데이트하는 루프"""
    while True:
        if tracker:
            try:
                tracker.check_lost_buses(timeout_seconds=180)
                tracker.update_predictions()
            except Exception as e:
                print(f"⚠ 백그라운드 오류: {e}")
        await asyncio.sleep(10)

# --- API 엔드포인트 ---

@app.post("/api/bus-arrival/batch")
async def receive_bus_data_batch(data_list: List[BusLocationData]):
    """(새로운 스키마) 노선 기반 버스 위치 데이터 리스트를 수신합니다."""
    if not tracker:
        raise HTTPException(503, "서버가 아직 준비되지 않았습니다.")
    
    # Pydantic 모델을 dict 리스트로 변환하여 트래커에 전달
    tracker.process_batch([d.dict() for d in data_list])
    return {"status": "success", "message": f"{len(data_list)} 건의 데이터 처리 완료"}

@app.get("/api/buses", response_model=List[BusInfoResponse])
async def get_all_buses():
    """추적 중인 모든 버스의 현재 상태를 반환합니다."""
    if not tracker:
        raise HTTPException(503, "서버가 아직 준비되지 않았습니다.")
    return tracker.get_all_buses()

@app.get("/api/buses/route/{route_id}", response_model=List[BusInfoResponse])
async def get_by_route(route_id: str):
    """특정 노선(route_id)에 해당하는 모든 버스의 상태를 반환합니다."""
    if not tracker:
        raise HTTPException(503, "서버가 아직 준비되지 않았습니다.")
    all_buses = tracker.get_all_buses()
    return [b for b in all_buses if b["routeid"] == route_id]

@app.get("/api/buses/vehicle/{vehicle_no}", response_model=Optional[BusInfoResponse])
async def get_by_vehicle(vehicle_no: str):
    """특정 차량번호(vehicle_no)를 가진 버스의 상태를 반환합니다."""
    if not tracker:
        raise HTTPException(503, "서버가 아직 준비되지 않았습니다.")
    all_buses = tracker.get_all_buses()
    return next((b for b in all_buses if b["vehicleno"] == vehicle_no), None)

@app.get("/api/status")
async def get_status():
    """서버의 현재 상태와 추적 중인 버스 수를 반환합니다."""
    if not tracker:
        return {"status": "initializing", "message": "Tracker not initialized"}

    buses = tracker.get_all_buses()
    active = sum(1 for b in buses if b["status"] == "active")
    predicted = sum(1 for b in buses if b["status"] == "predicted")

    return {
        "status": "running",
        "total_buses_tracked": len(buses),
        "active_buses": active,
        "predicted_buses": predicted,
        "predictor_loaded": predictor is not None,
        "route_map_loaded": bool(tracker.route_map),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/")
async def root():
    return {"message": "Gumi Real-time Bus API (Route-based)", "docs": "/docs"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)