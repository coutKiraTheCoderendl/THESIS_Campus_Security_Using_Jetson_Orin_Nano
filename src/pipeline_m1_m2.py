import time
import cv2
import numpy as np
from ultralytics import YOLO

# --- Configuration ---
VIDEO_SOURCE = "video4.mp4"          # Change to "rtsp://user:pass@IP:554/..." for Hikvision demo
MODEL_PATH = "yolo26n.pt"
MONITORED_AREA_SQM = 25.0            # Calibrate to your school camera's visible floor area (m^2)
FLOW_SCALE = 0.25                    # Downscale factor for fast optical flow
SURGE_SPEED_THRESH = 2.5             # Tune based on camera distance and frame rate

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_SOURCE)

prev_gray = None
prev_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Module 1: Person Detection, Tracking & Crowd Density
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],                 # COCO class 0 = person
        imgsz=640,
        conf=0.35,
        verbose=False
    )

    boxes = results[0].boxes
    person_count = len(boxes) if boxes is not None else 0
    density = person_count / MONITORED_AREA_SQM

    if density < 0.5:
        density_level = "LOW"
    elif density < 1.5:
        density_level = "MODERATE"
    else:
        density_level = "HIGH"

    # 2. Module 2: Optical Flow Speed & Crowd Flow State
    small = cv2.resize(frame, (0, 0), fx=FLOW_SCALE, fy=FLOW_SCALE)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    mean_speed = 0.0
    flow_state = "INITIALIZING"

    if prev_gray is not None:
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mean_speed = float(np.mean(mag)) / FLOW_SCALE

        if mean_speed < 0.4:
            flow_state = "STATIC / CONGESTED" if density_level == "HIGH" else "CALM"
        elif mean_speed < SURGE_SPEED_THRESH:
            flow_state = "NORMAL FLOW"
        else:
            flow_state = "RAPID SURGE"

    prev_gray = gray

    # 3. Draw Detections & Unified HUD
    if boxes is not None and boxes.id is not None:
        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), track_id in zip(xyxy, ids):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(frame, f"ID:{track_id}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

    now = time.time()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now

    cv2.rectangle(frame, (10, 10), (430, 135), (20, 20, 20), -1)
    cv2.putText(frame, f"Count: {person_count} | Density: {density:.2f} p/m2 ({density_level})",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"Flow Speed: {mean_speed:.2f} px/f | State: {flow_state}",
                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Module 1 + 2 Combined Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()