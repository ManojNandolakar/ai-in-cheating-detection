# AI Cheating Detection System

## Overview

The AI Cheating Detection System is a computer vision-based application designed to monitor students during online or offline examinations and detect suspicious activities that may indicate cheating. The system uses real-time video analysis, face tracking, head pose estimation, and object detection to identify behaviors such as looking away from the screen, the presence of unauthorized devices, multiple people in the frame, and prolonged absence from the camera.

When suspicious behavior exceeds predefined thresholds, the system automatically generates a **"Cheating Detected"** alert and records the violation for further review.

The project combines OpenCV, MediaPipe, and YOLOv8 to provide an automated invigilation solution that can help educators maintain examination integrity.

## Features

* Real-time webcam monitoring
* Face detection and facial landmark tracking
* Head pose and attention analysis
* Detection of multiple persons in the camera frame
* Mobile phone and other object detection using YOLOv8
* Automatic **"Cheating Detected"** alerts
* Violation logging and evidence capture
* Web-based interface using Flask
* Automated reporting system

## Technologies Used

* Python
* OpenCV
* MediaPipe
* YOLOv8 (Ultralytics)
* Flask
* NumPy

## How It Works

1. The webcam continuously captures video frames.
2. MediaPipe tracks facial landmarks and estimates head orientation.
3. The attention monitoring module analyzes whether the student is looking at the screen.
4. YOLOv8 detects suspicious objects such as mobile phones and identifies additional people in the frame.
5. The system evaluates detected behaviors against predefined cheating rules.
6. When suspicious activity is detected, a **"Cheating Detected"** alert is displayed.
7. Violations are recorded and stored for later review.

## Project Structure

* `cheating_detection_demo.py` – Main application entry point
* `attention_system.py` – Attention and head pose analysis
* `add_feature.py` – Additional feature implementations
* `violations/` – Stores violation screenshots and logs
* `yolov8n.pt` – YOLOv8 model weights
* `face_landmarker.task` – MediaPipe face landmark model

## Applications

* Online examinations
* Remote assessments
* Educational institutions
* Certification tests
* Training and evaluation programs

## Future Improvements

* Eye-gaze tracking
* Audio-based cheating detection
* Multi-camera support
* Cloud-based monitoring dashboard
* Advanced AI behavior analysis

## Disclaimer

This project is intended for educational and research purposes. The system identifies suspicious behaviors that may indicate cheating and generates alerts based on predefined rules. Detection results may not always be accurate and should be reviewed by a human supervisor before making disciplinary decisions.


## If project not work on your device
this project is created on macbook if it is not working on windows then according to your device 
