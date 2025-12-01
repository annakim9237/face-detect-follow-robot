#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
smart_follow.py

- 특정 person_id 얼굴만 따라가는 기본 기능
- + 얼굴 정렬(눈 기준 회전 보정)
- + 코 위치 기반 간단 헤드포즈(yaw) → 방향 bias
- + YOLOv8 person 박스 기반 보디 추적 (얼굴 안 보일 때)

필요 라이브러리:
    pip install opencv-python numpy serial ultralytics
"""

import cv2, os, sys, time, serial, math
import numpy as np

# ---- YOLO 사용 여부 (설치 안 돼 있으면 자동으로 False로 전환됨) ----
USE_YOLO = True

try:
    if USE_YOLO:
        from ultralytics import YOLO
except Exception:
    print("⚠️ ultralytics not available, disabling YOLO.")
    USE_YOLO = False

# ---------- person id from CLI ----------
person_id = 1
if len(sys.argv) >= 2:
    try:
        person_id = int(sys.argv[1])
    except ValueError:
        print("⚠️ invalid person id, using 1")

FACES_DIR = os.path.expanduser(f"~/faces/person{person_id}")

# ---------- tuning (Anna follow tuning v1) ----------
# 새 타겟 후보로 인정할 임계값 (follow=False일 때)
NEW_TARGET_MAX_DIST = 50.0
# 이미 FOLLOW 중일 때 같은 사람으로 인정할 임계값 (조금 더 관대)
SAME_PERSON_MAX_DIST = 70.0
NEEDED_MATCHES = 5              # 연속 match 필요 프레임 수
CENTER_TOLERANCE = 40           # px
DIST_MARGIN = 0.15              # 15% 크기 차이면 거리 조정

PULSE_SEC = 0.12                # (지금은 쓰지 않지만 남겨둠)
SEND_COOLDOWN = 0.25
last_send = 0.0
last_cmd_sent = "S"             # 마지막으로 시리얼로 보낸 명령

# 헤드포즈 튜닝
HEAD_POSE_WEIGHT = 0.4      # 코 치우침이 방향에 얼마나 영향 줄지
HEAD_POSE_THRESH = 0.08     # 얼굴 폭 대비 코 치우침 비율 임계값

# YOLO 튜닝
YOLO_INFER_EVERY = 3        # N프레임마다 YOLO 수행
YOLO_CONF = 0.4

# 거리 기준 얼굴 폭 (첫 번째 좋은 매치에서 설정)
base_face_width = None

# follow 상태 & 로그
FOLLOW_ENABLED = False
LOG_PATH = os.path.expanduser("~/face_follow_log.txt")

LOST_STREAK = 0
LOST_LIMIT = 20             # 연속 20프레임 타겟 못 보면 follow OFF (조금 더 여유)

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

# ---------- face & eye & nose detectors ----------
FACE_CASCADE_PATHS = [
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
]
face_cascade_file = next((p for p in FACE_CASCADE_PATHS if os.path.exists(p)), None)
if not face_cascade_file:
    print("❌ Haar face cascade not found")
    sys.exit(1)
face_cascade = cv2.CascadeClassifier(face_cascade_file)

EYE_CASCADE_PATHS = [
    "/usr/share/opencv4/haarcascades/haarcascade_eye.xml",
    "/usr/share/opencv/haarcascades/haarcascade_eye.xml",
    "./haarcascade_eye.xml",
]
eye_cascade_file = next((p for p in EYE_CASCADE_PATHS if os.path.exists(p)), None)
if not eye_cascade_file:
    print("⚠️ eye cascade not found, face alignment will be basic.")
    eye_cascade = None
else:
    eye_cascade = cv2.CascadeClassifier(eye_cascade_file)
    print(f"✅ eye cascade loaded from {eye_cascade_file}")

NOSE_CASCADE_PATHS = [
    "/usr/share/opencv4/haarcascades/haarcascade_mcs_nose.xml",
    "/usr/share/opencv/haarcascades/haarcascade_mcs_nose.xml",
    "./haarcascade_mcs_nose.xml",
]
nose_cascade_file = next((p for p in NOSE_CASCADE_PATHS if os.path.exists(p)), None)
if not nose_cascade_file:
    print("⚠️ nose cascade not found, head pose will be limited.")
    nose_cascade = None
else:
    nose_cascade = cv2.CascadeClassifier(nose_cascade_file)
    print(f"✅ nose cascade loaded from {nose_cascade_file}")

def align_gray_face(face_gray):
    """
    눈 두 개를 찾아서 수평이 되도록 회전 보정.
    eye_cascade 없거나 눈이 잘 안 잡히면 원본 반환.
    """
    global eye_cascade
    if eye_cascade is None:
        return face_gray

    h, w = face_gray.shape[:2]
    upper_face = face_gray[0:int(h * 0.6), :]

    eyes = eye_cascade.detectMultiScale(
        upper_face,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(w // 10, h // 10)
    )

    if len(eyes) < 2:
        return face_gray

    eyes = sorted(eyes, key=lambda e: e[0])
    (x1, y1, w1, h1) = eyes[0]
    (x2, y2, w2, h2) = eyes[1]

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

    cx = (lx + rx) / 2.0
    cy = (ly + ry) / 2.0

    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    aligned = cv2.warpAffine(face_gray, rot_mat, (w, h), flags=cv2.INTER_LINEAR)

    return aligned

def estimate_head_yaw(face_gray):
    """
    얼굴(gray, 정렬된 상태 가정)에서 코 위치를 찾고,
    얼굴 중앙에서 얼마나 좌우로 치우쳤는지 비율(-0.5 ~ 0.5 정도)을 반환.
    음수: 코가 왼쪽 → 보통 고개가 오른쪽으로 돌아간 것
    양수: 코가 오른쪽 → 고개가 왼쪽으로 돌아간 것
    nose_cascade 없으면 0.0 반환.
    """
    global nose_cascade
    if nose_cascade is None:
        return 0.0

    h, w = face_gray.shape[:2]
    noses = nose_cascade.detectMultiScale(
        face_gray,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(w // 6, h // 6)
    )
    if len(noses) == 0:
        return 0.0

    noses = sorted(noses, key=lambda n: n[2] * n[3], reverse=True)
    (nx, ny, nw, nh) = noses[0]
    nose_center_x = nx + nw / 2.0
    face_center_x = w / 2.0

    offset = nose_center_x - face_center_x
    yaw_ratio = offset / float(w)
    return yaw_ratio  # 대략 -0.5 ~ 0.5

# ---------- load registered faces ----------
if not os.path.isdir(FACES_DIR):
    print("❌ folder not found:", FACES_DIR)
    sys.exit(1)

def img_to_vec(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = align_gray_face(img)
    img = cv2.resize(img, (100, 100))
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

# ---------- YOLO model ----------
if USE_YOLO:
    try:
        yolo_model = YOLO("yolov8n.pt")  # 자동 다운로드
        print("✅ YOLOv8n model loaded.")
    except Exception as e:
        print(f"⚠️ YOLO load failed: {e}")
        USE_YOLO = False

# ---------- camera ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ camera open failed")
    sys.exit(1)

match_streak = 0
frame_idx = 0

print("🤖 starting SMART follow loop... (Ctrl+C to quit)")

def face_vec_and_yaw_from_frame(frame, box):
    (x, y, w, h) = box
    face = frame[y:y+h, x:x+w]
    face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face_gray = align_gray_face(face_gray)
    yaw_ratio = estimate_head_yaw(face_gray)
    face_gray = cv2.resize(face_gray, (100, 100))
    face_gray = normalize_face(face_gray)
    vec = face_gray.flatten().astype("float32")
    return vec, yaw_ratio
print("⏳ Waiting 5 seconds before start...")
time.sleep(5)
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ frame read failed")
        break

    frame_idx += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))

    h, w = frame.shape[:2]
    center_x = w // 2

    move_cmd = "S"
    direction_msg = "STOP (no target)"
    min_dist = None
    same_person = False
    yaw_ratio = 0.0
    used_yolo = False

    # 1) 우선 얼굴 기반 처리
    if len(faces) > 0:
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (fx, fy, fw, fh) = faces[0]

        face_vec, yaw_ratio = face_vec_and_yaw_from_frame(frame, (fx, fy, fw, fh))
        dists = np.abs(registered - face_vec).mean(axis=1)
        min_dist = float(dists.min())

        # ✅ follow 여부에 따라 임계값 다르게 적용
        if FOLLOW_ENABLED:
            threshold = SAME_PERSON_MAX_DIST
        else:
            threshold = NEW_TARGET_MAX_DIST
        same_person = min_dist < threshold

        if same_person:
            match_streak += 1
            LOST_STREAK = 0
        else:
            log_event(f"Other face detected (dist={min_dist:.1f})")
            match_streak = 0
            if FOLLOW_ENABLED:
                LOST_STREAK += 1
                if LOST_STREAK >= LOST_LIMIT:
                    FOLLOW_ENABLED = False
                    LOST_STREAK = 0
                    log_event("FOLLOW DISABLED: target lost (other face)")
                    print("⛔ target lost, follow mode OFF")

        if same_person and match_streak >= NEEDED_MATCHES:
            if base_face_width is None:
                base_face_width = float(fw)
                print(f"📏 baseline face width set to {base_face_width:.1f}")

            if not FOLLOW_ENABLED:
                print(f"🎯 Target candidate detected (dist={min_dist:.1f}, streak={match_streak})")
                ans = input("➡ Follow this person? [y/N]: ").strip().lower()
                if ans == "y":
                    print("⏳ Waiting 5 seconds before start...")
                    time.sleep(5)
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

            if FOLLOW_ENABLED:
                face_center_x = fx + fw // 2

                # 기본 diff: 화면 중심 vs 얼굴 중심
                diff_x = face_center_x - center_x

                # --- 헤드포즈 bias 적용 ---
                # yaw_ratio < 0: 코가 왼쪽 → 보통 고개 오른쪽
                # yaw_ratio > 0: 코가 오른쪽 → 고개 왼쪽
                if abs(yaw_ratio) > HEAD_POSE_THRESH:
                    diff_x += HEAD_POSE_WEIGHT * yaw_ratio * fw

                too_close = False
                too_far = False
                if base_face_width is not None:
                    if fw > base_face_width * (1 + DIST_MARGIN):
                        too_close = True
                    elif fw < base_face_width * (1 - DIST_MARGIN):
                        too_far = True

                if abs(diff_x) > CENTER_TOLERANCE:
                    if diff_x < 0:
                        if too_far:
                            move_cmd = "FL"
                            direction_msg = f"DIAG: FORWARD + LEFT (yaw={yaw_ratio:.2f})"
                        elif too_close:
                            move_cmd = "BL"
                            direction_msg = f"DIAG: BACKWARD + LEFT (yaw={yaw_ratio:.2f})"
                        else:
                            move_cmd = "L"
                            direction_msg = f"TURN: LEFT (yaw={yaw_ratio:.2f})"
                    else:
                        if too_far:
                            move_cmd = "FR"
                            direction_msg = f"DIAG: FORWARD + RIGHT (yaw={yaw_ratio:.2f})"
                        elif too_close:
                            move_cmd = "BR"
                            direction_msg = f"DIAG: BACKWARD + RIGHT (yaw={yaw_ratio:.2f})"
                        else:
                            move_cmd = "R"
                            direction_msg = f"TURN: RIGHT (yaw={yaw_ratio:.2f})"
                else:
                    if too_far:
                        move_cmd = "B"
                        direction_msg = "DIST: come BACKWARD"
                    elif too_close:
                        move_cmd = "F"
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
        # 얼굴 자체가 안 보일 때 → YOLO fallback 시도
        match_streak = 0
        if FOLLOW_ENABLED and USE_YOLO and (frame_idx % YOLO_INFER_EVERY == 0):
            results = yolo_model(frame, imgsz=416, verbose=False)
            boxes = []
            for r in results:
                if r.boxes is None:
                    continue
                for b in r.boxes:
                    cls_id = int(b.cls[0])
                    # COCO class 0: person
                    if cls_id == 0:
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        conf = float(b.conf[0])
                        if conf >= YOLO_CONF:
                            boxes.append((x1, y1, x2, y2, conf))
            if boxes:
                used_yolo = True
                boxes = sorted(boxes, key=lambda bb: (bb[3]-bb[1])*(bb[2]-bb[0]), reverse=True)
                x1, y1, x2, y2, conf = boxes[0]
                bx = int(x1); by = int(y1); bw = int(x2 - x1); bh = int(y2 - y1)

                body_center_x = bx + bw // 2
                diff_x = body_center_x - center_x

                # body width로 거리 판단 (얼굴 대신)
                too_close = False
                too_far = False
                if base_face_width is not None:
                    # 대충 얼굴폭 ~ 몸폭 비율 감안해서 heuristic
                    target_body_w = base_face_width * 4.0
                    if bw > target_body_w * (1 + DIST_MARGIN):
                        too_close = True
                    elif bw < target_body_w * (1 - DIST_MARGIN):
                        too_far = True

                if abs(diff_x) > CENTER_TOLERANCE:
                    if diff_x < 0:
                        if too_far:
                            move_cmd = "FL"
                            direction_msg = "YOLO: FORWARD + LEFT (no face)"
                        elif too_close:
                            move_cmd = "BL"
                            direction_msg = "YOLO: BACKWARD + LEFT (no face)"
                        else:
                            move_cmd = "L"
                            direction_msg = "YOLO: TURN LEFT (no face)"
                    else:
                        if too_far:
                            move_cmd = "FR"
                            direction_msg = "YOLO: FORWARD + RIGHT (no face)"
                        elif too_close:
                            move_cmd = "BR"
                            direction_msg = "YOLO: BACKWARD + RIGHT (no face)"
                        else:
                            move_cmd = "R"
                            direction_msg = "YOLO: TURN RIGHT (no face)"
                else:
                    if too_far:
                        move_cmd = "B"
                        direction_msg = "YOLO: BACKWARD (no face)"
                    elif too_close:
                        move_cmd = "F"
                        direction_msg = "YOLO: FORWARD (no face)"
                    else:
                        move_cmd = "S"
                        direction_msg = "YOLO: centered & good distance"
            else:
                LOST_STREAK += 1
                move_cmd = "S"
                direction_msg = "STOP: no face, no person"
        else:
            LOST_STREAK += 1
            move_cmd = "S"
            direction_msg = "STOP: no face detected"

        if FOLLOW_ENABLED and LOST_STREAK >= LOST_LIMIT:
            FOLLOW_ENABLED = False
            LOST_STREAK = 0
            log_event("FOLLOW DISABLED: target lost (no face/person)")
            print("⛔ target lost, follow mode OFF")

    print(
        f"[p{person_id}] cmd={move_cmd} | {direction_msg} | "
        f"dist={min_dist} | yaw={yaw_ratio:.2f} | "
        f"follow={FOLLOW_ENABLED} | yolo={used_yolo}"
    )

    # ✅ 뚝뚝 끊기지 않게: 명령이 "바뀔 때만" 시리얼로 보내기
    now = time.time()
    if ser and (now - last_send) > SEND_COOLDOWN:
        try:
            if move_cmd != last_cmd_sent:
                ser.write((move_cmd + "\n").encode())
                last_cmd_sent = move_cmd
            last_send = now
        except Exception as e:
            print("⚠️ serial write error:", e)

cap.release()
print("👋 camera released, bye")

