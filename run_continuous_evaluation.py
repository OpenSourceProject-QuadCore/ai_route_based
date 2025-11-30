import os
import uvicorn
import sys

# Windows에서 asyncio 이벤트 루프 정책 설정 (uvicorn/fastapi 실행 시 필요할 수 있음)
if sys.platform == "win32":
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

def run_in_continuous_eval_mode():
    """
    모든 활성 버스에 대해 상시적으로 예측-평가를 수행하는 모드로 서버를 실행합니다.
    """
    print("="*60)
    print("--- 서버를 실시간 상시 평가 모드로 시작합니다 ---")
    print(" > '활성' 상태의 버스가 정류장을 지날 때마다 다음 정류장까지의 소요시간을 예측합니다.")
    print(" > 해당 버스가 다음 정류장에 도착하면, 예측 값과 실제 소요 시간의 차이를 출력합니다.")
    print("="*60)

    # 상시 평가 로직을 활성화하는 환경 변수 설정
    os.environ["ENABLE_CONTINUOUS_EVALUATION"] = "1"

    # 메인 FastAPI 애플리케이션 실행
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    run_in_continuous_eval_mode()
