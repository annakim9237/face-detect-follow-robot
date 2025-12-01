#!/usr/bin/env python3
"""
Tap-style serial controller (keep-sending version):
- default pulse: 0.12 sec  (python3 test_move2.py)
- override:       python3 test_move2.py --pulse 3
"""

import time
import argparse
import serial

PORT = "/dev/ttyUSB0"
BAUD = 115200
DEFAULT_PULSE = 0.12   # fallback


def send_line(ser, txt: str):
    ser.write((txt + "\n").encode("ascii"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pulse",
        type=float,
        default=DEFAULT_PULSE,
        help="move duration in seconds (e.g. 0.08, 0.15, 0.2, 3.0)",
    )
    args = parser.parse_args()

    pulse_sec = args.pulse

    print(f"[INFO] opening {PORT} at {BAUD} ...")
    # with 블록 쓰면 자동으로 close() 해줘서 try/finally 필요 없음
    with serial.Serial(PORT, BAUD, timeout=1) as ser:
        time.sleep(2.0)
        print("[INFO] connected.")
        print("Commands: F B L R FR FL BR BL S, q=quit")
        print(f"[INFO] pulse mode = {pulse_sec} sec\n")

        while True:
            cmd = input("> ").strip()
            if not cmd:
                continue

            # quit
            if cmd.lower() == "q":
                send_line(ser, "S")
                print("[INFO] quit.")
                break

            cmd = cmd.upper()
            allowed = {"F", "B", "L", "R", "FR", "FL", "BR", "BL", "S"}
            if cmd not in allowed:
                print("[WARN] not allowed.")
                continue

            # 🔹 정지 명령은 한 번만 보내고 끝
            if cmd == "S":
                send_line(ser, "S")
                print("[INFO] sent: S")
                continue

            # 🔹 여기부터: 일정 시간 동안 같은 명령을 반복 전송
            t_end = time.time() + pulse_sec
            print(f"[INFO] start: {cmd} for {pulse_sec} sec")

            while time.time() < t_end:
                send_line(ser, cmd)
                print(f"[INFO] keep sending: {cmd}")
                # 아두이노 CMD_TIMEOUT(500ms)보다 짧게 → 0.2초
                time.sleep(0.2)

            # 마지막에 자동 정지
            send_line(ser, "S")
            print("[INFO] auto-stop\n")

    print("[INFO] closed.")


if __name__ == "__main__":
    main()
