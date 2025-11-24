import pandas as pd

if __name__ == "__main__":
    # 1. data.go.kr에서 받은 원본 CSV (한글 깨지는 그 파일)
    src = "국토교통부_정류장 현황_20250613.csv"

    # 2. UTF-8로 다시 저장할 파일
    dst = "정류장_현황_utf8.csv"

    # CP949로 읽고
    df = pd.read_csv(src, encoding="cp949")

    # UTF-8로 다시 저장
    df.to_csv(dst, index=False, encoding="utf-8")

    print("변환 완료:", dst)
