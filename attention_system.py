import cv2
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

# =============================
# LOAD MODELS
# =============================

# YOLO
yolo_model = YOLO("yolov8n.pt")

# MediaPipe Face Landmarker
base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=True,
    num_faces=1
)
face_detector = vision.FaceLandmarker.create_from_options(options)

# =============================
# ATTENTION SETTINGS
# =============================

attention_score = 100
MAX_SCORE = 100
MIN_SCORE = 0

DECAY_LOOK = 0.5
DECAY_PHONE = 1.5
RECOVERY = 0.3

LOW_SCORE_THRESHOLD = 40
CHEAT_DURATION = 3  # seconds

low_score_start = None
cheating = False

# =============================
# HEAD DIRECTION FUNCTION
# =============================

def get_head_direction(matrix):
    rmat = matrix.reshape(4, 4)
    yaw = np.arctan2(rmat[1, 0], rmat[0, 0]) * 180 / np.pi

    if yaw > 15:
        return "Left"
    elif yaw < -15:
        return "Right"
    else:
        return "Forward"

# =============================
# START CAMERA
# =============================

cap = cv2.VideoCapture(0)

print("Press Q to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()

    # =============================
    # YOLO DETECTION
    # =============================

    results = yolo_model(frame, verbose=False)
    phone_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = yolo_model.names[cls]

            if label == "cell phone":
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, "Phone",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

    # =============================
    # HEAD POSE DETECTION
    # =============================

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = face_detector.detect(mp_image)

    direction = "No Face"

    if result.facial_transformation_matrixes:
        matrix = result.facial_transformation_matrixes[0]
        direction = get_head_direction(matrix)

    # =============================
    # ATTENTION SCORE LOGIC
    # =============================

    if direction != "Forward":
        attention_score -= DECAY_LOOK

    if phone_detected:
        attention_score -= DECAY_PHONE

    if direction == "Forward" and not phone_detected:
        attention_score += RECOVERY

    attention_score = max(MIN_SCORE, min(MAX_SCORE, attention_score))

    # =============================
    # CHEATING LOGIC (TIME-BASED)
    # =============================

    if attention_score < LOW_SCORE_THRESHOLD:
        if low_score_start is None:
            low_score_start = current_time
        elif current_time - low_score_start >= CHEAT_DURATION:
            cheating = True
    else:
        low_score_start = None
        cheating = False

    # =============================
    # DISPLAY INFO
    # =============================

    # Head Direction
    cv2.putText(frame,
                f"Head: {direction}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 0),
                2)

    # Attention Score Color Logic
    score_color = (0, 255, 0)
    if attention_score < 60:
        score_color = (0, 165, 255)
    if attention_score < 40:
        score_color = (0, 0, 255)

    cv2.putText(frame,
                f"Attention Score: {int(attention_score)}%",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                score_color,
                2)

    # Cheating Warning
    if cheating:
        cv2.putText(frame,
                    "CHEATING DETECTED",
                    (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3)

    cv2.imshow("AI Exam Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

