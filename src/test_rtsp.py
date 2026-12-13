import os
import time
import cv2
from ultralytics import YOLO

# Force TCP transport so RTSP frames do not drop or smear over the network
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

model = YOLO("yolo26n.pt")

# Use Channels/101 (4MP main stream) or Channels/102 (sub-stream, higher FPS)
rtsp_url = "rtsp://admin:thesis2026@192.168.1.64:554/Streaming/Channels/101"
cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("Error: Could not open Hikvision RTSP stream. Check IP, password, and router subnet.")
    exit(1)

WINDOW_NAME = "Jetson Person Detection Demo"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)

print("Running person detection... Press 'q' in the video window to stop.")
prev_time = time.perf_counter()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Warning: Lost frame from camera stream.")
        break

    # classes=[0] restricts detection strictly to 'person' on GPU (device=0)
    results = model.predict(frame, classes=[0], conf=0.5, imgsz=640, device=0, verbose=False)
    annotated_frame = results[0].plot()

    curr_time = time.perf_counter()
    fps = 1.0 / max(curr_time - prev_time, 1e-6)
    prev_time = curr_time

    person_count = len(results[0].boxes)
    cv2.putText(
        annotated_frame,
        f"Persons: {person_count} | FPS: {fps:.1f}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 255, 0),
        2,
    )

    cv2.imshow(WINDOW_NAME, annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()