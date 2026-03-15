import cv2
import mediapipe as mp
import numpy as np
import time
import os
from datetime import datetime
from ultralytics import YOLO

# =========================
# Setup
# =========================
if not os.path.exists("violations"):
    os.makedirs("violations")

# Load YOLO model
yolo_model = YOLO("yolov8n.pt")

# Load MediaPipe Face Landmarker
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    output_facial_transformation_matrixes=True,
    num_faces=1
)

landmarker = FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

cheat_start = None
CHEAT_TIME = 3
frame_timestamp = 0

print("AI Exam Monitoring Started")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # =========================
    # Head Pose Detection
    # =========================
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect_for_video(mp_image, frame_timestamp)
    frame_timestamp += 1

    direction = "Forward"

    if result.facial_transformation_matrixes:
        matrix = result.facial_transformation_matrixes[0]
        rmat = np.array(matrix).reshape(4, 4)

        sy = np.sqrt(rmat[0, 0]**2 + rmat[1, 0]**2)
        singular = sy < 1e-6

        if not singular:
            x = np.arctan2(rmat[2, 1], rmat[2, 2])
            y = np.arctan2(-rmat[2, 0], sy)
        else:
            x = np.arctan2(-rmat[1, 2], rmat[1, 1])
            y = np.arctan2(-rmat[2, 0], sy)

        pitch = np.degrees(x)
        yaw = np.degrees(y)

        if yaw > 20:
            direction = "Looking Left"
        elif yaw < -20:
            direction = "Looking Right"
        elif pitch > 20:
            direction = "Looking Down"
        elif pitch < -20:
            direction = "Looking Up"

    cv2.putText(frame, direction, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # =========================
    # YOLO Phone Detection
    # =========================
    yolo_results = yolo_model(frame, verbose=False)

    phone_detected = False

    for r in yolo_results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]

            if label == "cell phone":
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              (0, 0, 255), 3)
                cv2.putText(frame, "PHONE DETECTED",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 2)

    # =========================
    # Cheating Logic
    # =========================
    violation = False

    if direction != "Forward":
        violation = True

    if phone_detected:
        violation = True

    if violation:
        if cheat_start is None:
            cheat_start = time.time()
        elif cheat_start != -1 and time.time() - cheat_start > CHEAT_TIME:
            cv2.putText(frame, "CHEATING DETECTED!",
                        (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 255), 3)

            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            image_path = f"violations/violation_{timestamp}.jpg"
            cv2.imwrite(image_path, frame)

            with open("violations/log.txt", "a") as f:
                f.write(f"Cheating detected at {timestamp}\n")

            print(f"Violation saved: {image_path}")

            cheat_start = -1
    else:
        cheat_start = None

    cv2.imshow("AI Exam Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

