import os
import uvicorn
import sys

# Windows에서 asyncio 이벤트 루프 정책 설정 (uvicorn/fastapi 실행 시 필요할 수 있음)
if sys.platform == "win32":
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

def run_in_eval_mode():
    """
    실시간 예측-실제 값 비교 모드로 서버를 실행합니다.
    """
    print("="*60)
    print("--- 서버를 실시간 평가 모드로 시작합니다 ---")
    print(" > '예측' 상태의 버스에 새로운 API 데이터가 수신되면,")
    print(" > 예측 값과 실제 값의 차이가 콘솔에 출력됩니다.")
    print("="*60)

    # bus_tracker에서 비교 로그를 활성화하는 환경 변수 설정
    os.environ["ENABLE_EVALUATION_LOG"] = "1"

    # 메인 FastAPI 애플리케이션 실행
    # uvicorn.run()은 문자열 경로를 사용하는 것이 일반적이며,
    # 이렇게 하면 reload 기능도 정상적으로 동작합니다.
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    run_in_eval_mode()
