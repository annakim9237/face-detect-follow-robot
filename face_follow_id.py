#!/usr/bin/env python3
import cv2, os, sys, time, serial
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
MATCH_THRESHOLD = 65.0
NEEDED_MATCHES = 3
CENTER_TOLERANCE = 40        # px
DIST_MARGIN = 0.15           # 15% bigger/smaller than baseline

PULSE_SEC = 0.12
SEND_COOLDOWN = 0.25
last_send = 0.0

# first good face size
base_face_width = None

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

# ---------- load faces ----------
if not os.path.isdir(FACES_DIR):
    print("❌ folder not found:", FACES_DIR)
    sys.exit(1)

def img_to_vec(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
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

# ---------- face detector ----------
CASCADE_PATHS = [
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
]
cascade_file = next((p for p in CASCADE_PATHS if os.path.exists(p)), None)
if not cascade_file:
    print("❌ Haar cascade not found")
    sys.exit(1)
face_cascade = cv2.CascadeClassifier(cascade_file)

# ---------- camera ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ camera open failed")
    sys.exit(1)

match_streak = 0

def face_vec_from_frame(frame, box):
    (x, y, w, h) = box
    face = frame[y:y+h, x:x+w]
    face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(face, (100, 100))
    face = normalize_face(face)
    return face.flatten().astype("float32")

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

    if len(faces) > 0:
        # biggest face
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (x, y, fw, fh) = faces[0]

        face_vec = face_vec_from_frame(frame, (x, y, fw, fh))
        dists = np.abs(registered - face_vec).mean(axis=1)
        min_dist = float(dists.min())

        same_person = min_dist < MATCH_THRESHOLD
        if same_person:
            match_streak += 1
        else:
            match_streak = 0

        if same_person and match_streak >= NEEDED_MATCHES:
            if base_face_width is None:
                base_face_width = float(fw)
                print(f"📏 baseline face width set to {base_face_width:.1f}")

            face_center_x = x + fw // 2
            diff_x = face_center_x - center_x  # +면 화면 오른쪽, -면 화면 왼쪽

            # distance compare to baseline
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
                    # 얼굴이 화면 '왼쪽'에 있음
                    # 👉 이제는 로봇도 '왼쪽'으로 가게 (이전과 반대)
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
                    # 얼굴이 화면 '오른쪽'에 있음
                    # 👉 로봇을 오른쪽으로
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
                # centered horizontally -> just distance
                if too_far:
                    move_cmd = "B"   # person is far → robot comes back
                    direction_msg = "DIST: come BACKWARD"
                elif too_close:
                    move_cmd = "F"   # person is close → robot goes forward
                    direction_msg = "DIST: go FORWARD"
                else:
                    move_cmd = "S"
                    direction_msg = "HOLD: centered & good distance"
        else:
            move_cmd = "S"
            direction_msg = f"STOP: not same person (dist={min_dist:.1f})"
    else:
        match_streak = 0
        move_cmd = "S"
        direction_msg = "STOP: no face detected"

    print(
        f"[p{person_id}] cmd={move_cmd} | {direction_msg} | "
        f"dist={min_dist} | streak={match_streak} | base={base_face_width}"
    )

    # send with pulse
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
