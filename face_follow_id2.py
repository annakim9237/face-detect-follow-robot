#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
face_follow_id.py
- 특정 person_id 얼굴만 학습해서
- 그 사람이 맞으면만 따라가는 로봇 컨트롤
- 얼굴 정렬(눈 기준 회전 보정) + CLAHE + 거리 기반 추적
"""

import cv2, os, sys, time, serial, math
import numpy as np

# ---------- person id from CLI ----------
person_id = 1
if len(sys.argv) >= 2:
    try:
        person_id = int(sys.argv[1])
    except ValueError:
        print("⚠️ invalid person id, using 1")

FACES_DIR = os.path.expanduser(f"~/faces/person{person_id}")

# ---------- tuning ----------
MATCH_THRESHOLD = 45.0      # ✔ 너/남 구분 임계값 (필요하면 조절)
NEEDED_MATCHES = 5          # ✔ 연속 매치 프레임 수
CENTER_TOLERANCE = 40       # px, 중앙에서 얼마나 벗어나야 회전할지
DIST_MARGIN = 0.15          # 15% 크기 차이로 거리 판단

PULSE_SEC = 0.12            # 모터 펄스 길이
SEND_COOLDOWN = 0.25        # 시리얼 전송 최소 간격
last_send = 0.0

# 거리 기준 얼굴 폭 (첫 매치 시 설정)
base_face_width = None

# follow 상태 & 로그
FOLLOW_ENABLED = False      # True일 때만 실제로 따라감
LOG_PATH = os.path.expanduser("~/face_follow_log.txt")

# 타겟을 잃었는지 체크하는 카운터
LOST_STREAK = 0
LOST_LIMIT = 10             # ✔ 연속 10프레임 타겟이 아니면 follow OFF


def log_event(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_PATH, "a") as f:
        f.write(f"[{ts}] {msg}\n")


# ---------- serial init ----------
SERIAL_PORT = "/dev/ttyUSB0"
BAUD = 115200
try:
    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=1)
    time.sleep(2)
    print(f"✅ Serial connected to {SERIAL_PORT}")
except Exception as e:
    print(f"⚠️ Serial connection failed: {e}")
    ser = None

# ---------- normalize ----------
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
def normalize_face(gray):
    return clahe.apply(gray)


# ---------- face & eye detectors ----------
CASCADE_PATHS = [
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
]
cascade_file = next((p for p in CASCADE_PATHS if os.path.exists(p)), None)
if not cascade_file:
    print("❌ Haar cascade not found")
    sys.exit(1)
face_cascade = cv2.CascadeClassifier(cascade_file)

EYE_CASCADE_PATHS = [
    "/usr/share/opencv4/haarcascades/haarcascade_eye.xml",
    "/usr/share/opencv/haarcascades/haarcascade_eye.xml",
    "./haarcascade_eye.xml",
]
eye_cascade_file = next((p for p in EYE_CASCADE_PATHS if os.path.exists(p)), None)
if not eye_cascade_file:
    print("⚠️ eye cascade not found, alignment will be skipped")
    eye_cascade = None
else:
    eye_cascade = cv2.CascadeClassifier(eye_cascade_file)
    print(f"✅ eye cascade loaded from {eye_cascade_file}")


def align_gray_face(face_gray):
    """
    눈 두 개를 찾아서 수평이 되도록 회전 보정.
    eye_cascade 없거나 눈이 잘 안 잡히면 원본 반환.
    """
    global eye_cascade
    if eye_cascade is None:
        return face_gray

    h, w = face_gray.shape[:2]
    upper_face = face_gray[0:int(h * 0.6), :]  # 얼굴 윗부분만 눈 탐색

    eyes = eye_cascade.detectMultiScale(
        upper_face,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(w // 10, h // 10)
    )

    if len(eyes) < 2:
        # 눈 2개 미만 → 정렬 스킵
        return face_gray

    # x 기준으로 정렬해서 왼눈/오른눈 선택
    eyes = sorted(eyes, key=lambda e: e[0])
    (x1, y1, w1, h1) = eyes[0]  # 왼쪽 눈
    (x2, y2, w2, h2) = eyes[1]  # 오른쪽 눈

    # upper_face 기준 눈 중심
    left_center  = (x1 + w1 / 2.0, y1 + h1 / 2.0)
    right_center = (x2 + w2 / 2.0, y2 + h2 / 2.0)

    lx, ly = left_center
    rx, ry = right_center

    dx = rx - lx
    dy = ry - ly
    if dx == 0:
        return face_gray

    angle_rad = math.atan2(dy, dx)
    angle_deg = angle_rad * 180.0 / math.pi

    # 두 눈의 중간 지점을 회전 중심으로 사용
    cx = (lx + rx) / 2.0
    cy = (ly + ry) / 2.0

    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    aligned = cv2.warpAffine(face_gray, rot_mat, (w, h), flags=cv2.INTER_LINEAR)

    return aligned


# ---------- load registered faces ----------
if not os.path.isdir(FACES_DIR):
    print("❌ folder not found:", FACES_DIR)
    sys.exit(1)

def img_to_vec(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # 1) 얼굴 정렬
    img = align_gray_face(img)
    # 2) 크기 통일
    img = cv2.resize(img, (100, 100))
    # 3) 조명 보정
    img = normalize_face(img)

    return img.flatten().astype("float32")


registered = []
for name in os.listdir(FACES_DIR):
    if name.lower().endswith(".jpg"):
        v = img_to_vec(os.path.join(FACES_DIR, name))
        if v is not None:
            registered.append(v)

if not registered:
    print("❌ no images loaded from", FACES_DIR)
    sys.exit(1)

registered = np.stack(registered)
print(f"✅ loaded {registered.shape[0]} faces from {FACES_DIR}")
print(f"➡ logs will be saved to {LOG_PATH}")


# ---------- camera ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ camera open failed")
    sys.exit(1)

match_streak = 0  # 연속 same_person 카운트


def face_vec_from_frame(frame, box):
    (x, y, w, h) = box
    face = frame[y:y+h, x:x+w]
    face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    # 1) 얼굴 정렬
    face_gray = align_gray_face(face_gray)
    # 2) 크기 통일
    face_gray = cv2.resize(face_gray, (100, 100))
    # 3) 조명 보정
    face_gray = normalize_face(face_gray)

    return face_gray.flatten().astype("float32")


global LOST_STREAK

print("🤖 starting face follow loop... (Ctrl+C to quit)")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ frame read failed")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))

    h, w = frame.shape[:2]
    center_x = w // 2

    move_cmd = "S"
    direction_msg = "STOP (no face)"
    min_dist = None
    same_person = False

    if len(faces) > 0:
        # 가장 큰 얼굴 사용
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (x, y, fw, fh) = faces[0]

        face_vec = face_vec_from_frame(frame, (x, y, fw, fh))
        dists = np.abs(registered - face_vec).mean(axis=1)
        min_dist = float(dists.min())

        same_person = min_dist < MATCH_THRESHOLD
        if same_person:
            match_streak += 1
            LOST_STREAK = 0
        else:
            # 다른 사람으로 추정
            log_event(f"Other face detected (dist={min_dist:.1f})")
            match_streak = 0
            if FOLLOW_ENABLED:
                LOST_STREAK += 1
                if LOST_STREAK >= LOST_LIMIT:
                    FOLLOW_ENABLED = False
                    LOST_STREAK = 0
                    log_event("FOLLOW DISABLED: target lost (other face)")
                    print("⛔ target lost, follow mode OFF")

        # ---------- follow 허용 여부 확인 ----------
        if same_person and match_streak >= NEEDED_MATCHES:
            if base_face_width is None:
                base_face_width = float(fw)
                print(f"📏 baseline face width set to {base_face_width:.1f}")

            if not FOLLOW_ENABLED:
                print(f"🎯 Target candidate detected (dist={min_dist:.1f}, streak={match_streak})")
                ans = input("Is it right person to follow? [y/N]: ").strip().lower()
                if ans == "y":
                    FOLLOW_ENABLED = True
                    LOST_STREAK = 0
                    log_event(f"FOLLOW ENABLED for person{person_id} (dist={min_dist:.1f})")
                    print("✅ FOLLOW mode ON")
                else:
                    log_event(f"FOLLOW REJECTED by user (dist={min_dist:.1f})")
                    print("⏸ not following, waiting again...")
                    move_cmd = "S"
                    direction_msg = "STOP: user rejected follow"
                    match_streak = 0
            # FOLLOW_ENABLED == True 인 경우에만 실제 이동 계산
            if FOLLOW_ENABLED:
                face_center_x = x + fw // 2
                diff_x = face_center_x - center_x  # +면 화면 오른쪽, -면 화면 왼쪽

                too_close = False
                too_far = False
                if base_face_width is not None:
                    if fw > base_face_width * (1 + DIST_MARGIN):
                        too_close = True
                    elif fw < base_face_width * (1 - DIST_MARGIN):
                        too_far = True

                # =========================
                # LEFT / RIGHT SWAPPED HERE
                # =========================
                if abs(diff_x) > CENTER_TOLERANCE:
                    if diff_x < 0:
                        # 얼굴이 화면 '왼쪽'에 있음 → 로봇도 왼쪽
                        if too_far:
                            move_cmd = "FL"   # forward + left
                            direction_msg = "DIAG: FORWARD + LEFT"
                        elif too_close:
                            move_cmd = "BL"   # backward + left
                            direction_msg = "DIAG: BACKWARD + LEFT"
                        else:
                            move_cmd = "L"
                            direction_msg = "TURN: LEFT (swapped)"
                    else:
                        # 얼굴이 화면 '오른쪽'에 있음 → 로봇 오른쪽
                        if too_far:
                            move_cmd = "FR"
                            direction_msg = "DIAG: FORWARD + RIGHT"
                        elif too_close:
                            move_cmd = "BR"
                            direction_msg = "DIAG: BACKWARD + RIGHT"
                        else:
                            move_cmd = "R"
                            direction_msg = "TURN: RIGHT (swapped)"
                else:
                    # 좌우는 중앙 근처 → 거리만 보고 결정
                    if too_far:
                        move_cmd = "B"   # 멀다 → 로봇이 다가감 (너 쪽으로 BACKWARD)
                        direction_msg = "DIST: come BACKWARD"
                    elif too_close:
                        move_cmd = "F"   # 가깝다 → 로봇이 멀어짐 (앞으로)
                        direction_msg = "DIST: go FORWARD"
                    else:
                        move_cmd = "S"
                        direction_msg = "HOLD: centered & good distance"
        else:
            if not same_person and min_dist is not None:
                move_cmd = "S"
                direction_msg = f"STOP: not same person (dist={min_dist:.1f})"
            elif same_person:
                move_cmd = "S"
                direction_msg = f"WAIT: building streak ({match_streak}/{NEEDED_MATCHES})"
    else:
        # 얼굴 자체를 못 찾은 경우
        match_streak = 0
        move_cmd = "S"
        direction_msg = "STOP: no face detected"
        if FOLLOW_ENABLED:
            LOST_STREAK += 1
            if LOST_STREAK >= LOST_LIMIT:
                FOLLOW_ENABLED = False
                LOST_STREAK = 0
                log_event("FOLLOW DISABLED: target lost (no face)")
                print("⛔ target lost (no face), follow mode OFF")

    print(
        f"[p{person_id}] cmd={move_cmd} | {direction_msg} | "
        f"dist={min_dist} | streak={match_streak} | base={base_face_width} "
        f"| follow={FOLLOW_ENABLED}"
    )

    # 시리얼로 명령 전송 (펄스)
    now = time.time()
    if ser and (now - last_send) > SEND_COOLDOWN:
        try:
            if move_cmd == "S":
                ser.write(b"S\n")
            else:
                ser.write((move_cmd + "\n").encode())
                time.sleep(PULSE_SEC)
                ser.write(b"S\n")
            last_send = now
        except Exception as e:
            print("⚠️ serial write error:", e)

cap.release()
print("👋 camera released, bye")
