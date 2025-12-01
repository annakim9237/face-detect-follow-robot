#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
capture_faces.py
- 지정한 person_id의 얼굴을 빠르게 여러 장 캡쳐해서 저장
- 얼굴이 보이면 크롭해서 저장, 아니면 전체 프레임 저장
"""

import cv2, os, time, sys

# ----- 사람 번호 파라미터 -----
person_id = 1
if len(sys.argv) >= 2:
    try:
        person_id = int(sys.argv[1])
    except ValueError:
        print("⚠️ invalid person id, using 1")
        person_id = 1

save_dir = os.path.expanduser(f"~/faces/person{person_id}")
os.makedirs(save_dir, exist_ok=True)

# ----- 캡쳐 설정 (여기 숫자 바꿔도 됨) -----
num_photos = 120      # ✔ 더 많이
delay_sec  = 0.3      # ✔ 더 빨리 (0.3초 간격)

# 얼굴 검출기 경로들
CASCADE_PATHS = [
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
    "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
    "./haarcascade_frontalface_default.xml",
]

cascade_file = None
for p in CASCADE_PATHS:
    if os.path.exists(p):
        cascade_file = p
        break

if cascade_file is None:
    print("❌ Haar cascade not found. Install opencv haarcascades.")
    sys.exit(1)

face_cascade = cv2.CascadeClassifier(cascade_file)

# 카메라 열기
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ camera open failed")
    sys.exit(1)

print(f"📸 saving cropped faces to {save_dir}")
print("➡ Look at the camera and slowly move closer/farther and left/right/up/down.")
print(f"➡ I will capture {num_photos} photos at {delay_sec} second intervals.")

print("⏳ Waiting 5 seconds before capturing...")
time.sleep(5)

for i in range(num_photos):
    ret, frame = cap.read()
    if not ret:
        print("⚠️ frame read failed, skip")
        time.sleep(delay_sec)
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(60, 60)
    )

    out_path = os.path.join(save_dir, f"img_{i:03d}.jpg")

    if len(faces) > 0:
        # 제일 큰 얼굴만 저장
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (x, y, w, h) = faces[0]
        face_img = frame[y:y+h, x:x+w]
        cv2.imwrite(out_path, face_img)
        print(f"[{i+1}/{num_photos}] saved (cropped face): {out_path} (w={w}, h={h})")
    else:
        # 디버깅용으로 전체 프레임 저장
        cv2.imwrite(out_path, frame)
        print(f"[{i+1}/{num_photos}] saved (full, no face found): {out_path}")

    time.sleep(delay_sec)

cap.release()
print("✅ capture done")
