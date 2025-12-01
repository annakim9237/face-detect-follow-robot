#!/usr/bin/env python3
"""
Tap-style serial controller:
- default pulse: 3 sec
- you can override:  python3 test_move.py --pulse 0.2
"""

import time
import argparse
import serial

PORT = "/dev/ttyUSB0"
BAUD = 115200
DEFAULT_PULSE = 3   # fallback


def send_line(ser, txt: str):
    ser.write((txt + "\n").encode("ascii"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pulse", type=float, default=DEFAULT_PULSE,
                        help="move duration in seconds (e.g. 0.08, 0.15, 0.2)")
    args = parser.parse_args()

    pulse_sec = args.pulse

    print(f"[INFO] opening {PORT} at {BAUD} ...")
    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2.0)
    print("[INFO] connected.")
    print("Commands: F B L R FR FL BR BL S, q=quit")
    print(f"[INFO] pulse mode = {pulse_sec} sec\n")

    try:
        while True:
            cmd = input("> ").strip()
            if not cmd:
                continue

            if cmd.lower() == "q":
                send_line(ser, "S")
                print("[INFO] quit.")
                break

            cmd = cmd.upper()
            allowed = {"F", "B", "L", "R", "FR", "FL", "BR", "BL", "S"}
            if cmd not in allowed:
                print("[WARN] not allowed.")
                continue

            send_line(ser, cmd)
            print(f"[INFO] sent: {cmd}")

            if cmd != "S":
                time.sleep(pulse_sec)
                send_line(ser, "S")
                print("[INFO] auto-stop")
    finally:
        ser.close()
        print("[INFO] closed.")


if __name__ == "__main__":
    main()
