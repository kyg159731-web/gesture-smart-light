"""
collect_serial.py — 제스처 스마트 조명 프로젝트 · 1단계: PC 쪽 데이터 저장 스크립트

[무엇을 하는가]
  collect.ino 가 올라간 보드에 'r' 을 보내 한 번 기록시키고,
  돌아온 "-,-,-" + 128줄(x,y,z) 을 txt 파일에 이어 붙인다.
  한 번 기록할 때마다 저장/버리기를 고를 수 있어서, 잘못한 시도를
  바로 걸러낼 수 있다 (가비지 제거를 수집 단계에서 먼저 함).

[파일 위치·이름 규칙]  (학습 노트북이 이 규칙대로 읽는다)
  ../2_train/data/{제스처명}/output_{제스처명}_{사용자명}.txt
  예) ../2_train/data/circle/output_circle_kim.txt

[사용법]
  pip install pyserial
  python collect_serial.py --port COM5 --gesture circle --user kim --count 30
  (Mac 은 /dev/cu.usbmodemXXXX, 리눅스는 /dev/ttyACM0)
  ※ 아두이노 IDE 의 시리얼 모니터를 닫은 뒤 실행해야 포트를 열 수 있다.

[제스처명]  circle / swipe / lift / negative  (노트북의 GESTURES 와 같아야 함)
"""
import argparse
import os
import sys
import time

try:
    import serial  # pyserial
except ImportError:
    sys.exit("pyserial 이 없습니다:  pip install pyserial")

GESTURES = ["circle", "swipe", "lift", "negative"]
SAMPLES = 128            # collect.ino 의 SAMPLES_PER_GESTURE 와 같아야 함


def read_one_attempt(ser, timeout_s=15):
    """보드에 'r' 을 보내고 한 번의 시도(128줄)를 받아 리스트로 돌려준다.
    '#' 로 시작하는 안내 줄은 화면에만 보여주고 저장하지 않는다."""
    ser.reset_input_buffer()
    ser.write(b"r")
    ser.flush()
    rows, started = [], False
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        if line.startswith("#"):
            print("   보드:", line[1:].strip())
            if line.startswith("# DONE"):
                break
            continue
        if line == "-,-,-":
            started = True
            continue
        if started:
            parts = line.split(",")
            if len(parts) == 3:
                rows.append(line)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="보드 시리얼 포트 (예: COM5)")
    ap.add_argument("--gesture", required=True, choices=GESTURES)
    ap.add_argument("--user", required=True, help="수집 참여자 이름(영문, 예: kim)")
    ap.add_argument("--count", type=int, default=30, help="이번에 저장할 시도 횟수")
    ap.add_argument("--out", default=os.path.join("..", "2_train", "data"))
    args = ap.parse_args()

    folder = os.path.join(args.out, args.gesture)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"output_{args.gesture}_{args.user}.txt")

    # 이미 파일이 있으면 몇 번 저장돼 있는지 보여준다 (이어서 수집 가능)
    existing = 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            existing = sum(1 for l in f if l.strip() == "-,-,-")
    print(f"저장 파일: {path}  (기존 {existing}회)")

    ser = serial.Serial(args.port, 115200, timeout=1)
    # Nano 33 BLE(mbed)는 PC 가 DTR 신호를 켜야 "연결됨"으로 보고 데이터를 보낸다.
    # Windows 에서 기본값이 꺼져 있는 경우가 있어 직접 켠다.
    ser.dtr = True
    ser.rts = True
    time.sleep(2)  # 포트를 연 직후 보드가 안정될 시간을 준다

    saved = 0
    while saved < args.count:
        cmd = input(f"\n[{saved + 1}/{args.count}] Enter=기록 시작, q=종료 > ").strip().lower()
        if cmd == "q":
            break
        print("   3초 카운트다운 뒤 높은 '삑' 소리(초록 LED)가 나면 제스처를 하세요.")
        rows = read_one_attempt(ser)
        if len(rows) < SAMPLES:
            print(f"   ! {len(rows)}줄만 받았습니다. 이 시도는 버립니다.")
            if len(rows) == 0:
                print("   → 보드가 응답하지 않습니다. 확인할 것: ① 아두이노 IDE 시리얼 모니터를 닫았는지"
                      " ② 보드에 collect.ino 가 올라가 있는지 ③ 보드 리셋 버튼을 한 번 누른 뒤 다시 실행")
            continue
        keep = input("   저장할까요? Enter=저장, d=버리기 > ").strip().lower()
        if keep == "d":
            print("   버렸습니다.")
            continue
        with open(path, "a", encoding="utf-8") as f:
            f.write("-,-,-\n")
            f.write("\n".join(rows[:SAMPLES]) + "\n")
        saved += 1
        print(f"   저장 완료 (이 파일 누적 {existing + saved}회)")

    ser.close()
    print(f"\n끝. 이번에 {saved}회 저장했습니다 → {path}")


if __name__ == "__main__":
    main()
