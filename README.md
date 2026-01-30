# Face Detect Follow Robot

An autonomous robot system with face recognition and tracking capabilities. Built with OpenCV and YOLO to identify and follow specific individuals.


[![**Watch the video**](https://img.shields.io/badge/▶️%20Play%20Demo%20Video-blue?style=for-the-badge)](https://drive.google.com/file/d/1utfABIncloF9ycNS5VVR6UQAQ3fVVdho/view?usp=sharing)


## Key Features

- **Face Registration & Recognition**: Face detection and registration using Haar Cascade
- **Specific Person Tracking**: Selective tracking of registered faces only
- **Head Pose Estimation**: Face direction recognition based on nose position (yaw estimation)
- **Face Alignment**: Image rotation correction based on eye positions
- **YOLOv8 Integration**: Full-body tracking when face is not visible
- **Serial Communication**: Serial command transmission for Arduino/robot control

## Tech Stack

- **Computer Vision**: OpenCV (Haar Cascade)
- **Object Detection**: YOLOv8 (Ultralytics)
- **Hardware Control**: PySerial
- **Language**: Python 3

## Prerequisites

### Required Libraries

```bash
pip install opencv-python numpy serial ultralytics
```

### Haar Cascade Files

Automatically installed with OpenCV:
- `haarcascade_frontalface_default.xml`
- `haarcascade_eye.xml`
- `haarcascade_mcs_nose.xml`

## Getting Started

### 1. Register a Face

Capture face images with a specific person ID:

```bash
python3 capture_faces.py [person_id]
```

- Default person_id is 1
- 30 face photos will be saved to `~/faces/person{id}/` directory

**Advanced Capture (Version 2)**:
```bash
python3 capture_faces2.py [person_id]
```
- Real-time preview
- Manual capture by pressing spacebar

### 2. Test Robot Control

Test robot movements without hardware connection:

```bash
python3 test_move.py      # Basic 8-direction movement test
python3 test_move2.py     # Improved movement test
```

### 3. Run Face Tracking

#### Basic Version
```bash
python3 face_follow_id.py [person_id]
```

#### Smart Tracking (Recommended)
```bash
python3 smart_follow.py [person_id]
```

**Features**:
- Face alignment (rotation correction based on eyes)
- Head pose-based direction correction
- YOLOv8 person detection for tracking when face is not detected
- Adaptive thresholds (different matching thresholds based on follow state)

**Smart Tracking Variants**:
```bash
python3 smart_follow2.py [person_id]  # Enhanced version 2
python3 smart_follow3.py [person_id]  # Enhanced version 3
```

## Robot Control Commands

Commands sent to the robot via serial communication:

| Command | Action |
|---------|--------|
| `F` | Forward |
| `B` | Backward |
| `L` | Left |
| `R` | Right |
| `FL` | Forward + Left |
| `FR` | Forward + Right |
| `BL` | Backward + Left |
| `BR` | Backward + Right |
| `S` | Stop |

## Configuration (smart_follow.py)

### Tracking Parameters

```python
NEW_TARGET_MAX_DIST = 50.0      # Threshold for new target candidate
SAME_PERSON_MAX_DIST = 70.0     # Threshold for same person during follow
NEEDED_MATCHES = 5              # Required consecutive matching frames
CENTER_TOLERANCE = 40           # Center alignment tolerance (px)
DIST_MARGIN = 0.15              # Distance adjustment margin (15%)
```

### Head Pose Settings

```python
HEAD_POSE_WEIGHT = 0.4          # Influence of nose position on direction
HEAD_POSE_THRESH = 0.08         # Nose deviation threshold relative to face width
```

### YOLO Settings

```python
YOLO_INFER_EVERY = 3            # Run YOLO every N frames
YOLO_CONF = 0.4                 # YOLO confidence threshold
```

### Serial Settings

```python
SERIAL_PORT = "/dev/ttyUSB0"    # Arduino port
BAUD = 115200                   # Baud rate
```

## Project Structure

```
face-detect-follow-robot/
├── capture_faces.py        # Automatic face capture (30 photos)
├── capture_faces2.py       # Manual face capture (with preview)
├── camera_test.py          # Camera test
├── test_move.py            # Robot movement test
├── test_move2.py           # Robot movement test v2
├── face_follow_id.py       # Basic face tracking
├── face_follow_id2.py      # Enhanced face tracking
├── smart_follow.py         # Smart tracking (head pose + YOLO)
├── smart_follow2.py        # Smart tracking v2
└── smart_follow3.py        # Smart tracking v3
```

## How It Works

1. **Face Registration**: Detect face with Haar Cascade → Normalize → Vectorize and save
2. **Face Matching**: Detect face in real-time frame → Compare distance with registered faces
3. **Tracking Activation**: Ask user for tracking confirmation after N consecutive matches
4. **Direction Decision**: 
   - Determine left/right direction from face center position
   - Determine forward/backward distance from face size
   - Apply direction correction with head pose
5. **YOLO Assist**: Track full body with person class when face is not detected
6. **Command Transmission**: Send movement commands to robot via serial port

## Log Files

Tracking events are logged to `~/face_follow_log.txt`:
- Tracking enabled/disabled
- Other face detected
- Target lost

## Troubleshooting

### Camera Won't Open
```python
cap = cv2.VideoCapture(0)  # Try 1, 2 instead of 0
```

### Haar Cascade Files Not Found
```bash
# Ubuntu/Debian
sudo apt-get install opencv-data

# Or manual download
wget https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml
```

### Serial Port Permission Error
```bash
sudo usermod -a -G dialout $USER
# Requires re-login
```

## Use Cases

- **Personal Assistant Robot**: Follow owner around the house
- **Security Robot**: Track specific individuals
- **Interactive Robot**: Engage with recognized users
- **Education**: Learn computer vision and robotics

## Future Improvements

- Multi-person tracking
- Obstacle avoidance integration
- Voice command integration
- Mobile app control
- ROS integration
- Deep learning-based face recognition (e.g., FaceNet)

## Contributing

Issues and pull requests are always welcome!

## License

This project is created for personal learning and research purposes.

## Author

**annakim9237**

---

If this project helped you, please consider giving it a star!
