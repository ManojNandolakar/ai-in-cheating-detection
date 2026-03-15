import cv2
import mediapipe as mp
import numpy as np
import time
import csv
import os
from datetime import datetime
from ultralytics import YOLO

# -------------------------
# Initialize Models
# -------------------------

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=2,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

yolo_model = YOLO("yolov8n.pt")

# -------------------------
# Logging Setup
# -------------------------

log_file = "monitor_log.csv"

if not os.path.exists(log_file):
    with open(log_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Time", "Event", "Risk"])

def log_event(event, risk):
    with open(log_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().strftime("%H:%M:%S"), event, risk])

def save_screenshot(frame):
    filename = f"evidence_{int(time.time())}.png"
    cv2.imwrite(filename, frame)

# -------------------------
# Start Webcam
# -------------------------

cap = cv2.VideoCapture(0)
print("AI Interview Monitoring Started. Press Q to quit.")

looking_start = None
last_face_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    risk = 0
    event = "Normal"

    h, w, _ = frame.shape
    frame_center_x = w // 2
    frame_center_y = h // 2

    # -------------------------
    # FACE TRACKING
    # -------------------------

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        if len(results.multi_face_landmarks) > 1:
            risk = 0.9
            event = "Multiple Faces Detected"

        face_landmarks = results.multi_face_landmarks[0]
        nose = face_landmarks.landmark[1]

        nose_x = int(nose.x * w)
        nose_y = int(nose.y * h)

        dx = nose_x - frame_center_x
        dy = nose_y - frame_center_y

        if abs(dx) > 100:
            direction = "Looking Right" if dx > 0 else "Looking Left"
            if looking_start is None:
                looking_start = time.time()
            elif time.time() - looking_start > 2:
                risk = max(risk, 0.8)
                event = direction
        elif dy > 100:
            if looking_start is None:
                looking_start = time.time()
            elif time.time() - looking_start > 2:
                risk = max(risk, 0.75)
                event = "Looking Down"
        else:
            looking_start = None

        last_face_time = time.time()

    else:
        if time.time() - last_face_time > 3:
            risk = max(risk, 0.7)
            event = "Face Not Visible"

    # -------------------------
    # PHONE DETECTION (Improved Filtering)
    # -------------------------

    yolo_results = yolo_model(frame, verbose=False)

    for r in yolo_results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            width = x2 - x1
            height = y2 - y1
            area = width * height

            # STRICT FILTERING
            if label == "cell phone" and confidence > 0.7 and area > 8000:
                risk = max(risk, 0.95)
                event = "Phone Detected"

                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              (0, 0, 255), 2)
                cv2.putText(frame, "Phone Detected",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

    # -------------------------
    # Display Info
    # -------------------------

    cv2.putText(frame, f"Event: {event}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(frame, f"Risk: {risk}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # -------------------------
    # Logging & Screenshot
    # -------------------------

    if risk >= 0.7:
        log_event(event, risk)
        save_screenshot(frame)

    cv2.imshow("AI Interview Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
