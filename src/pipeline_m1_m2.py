import time
import math
from collections import deque
import cv2
import numpy as np
from ultralytics import YOLO

# --- Configuration ---
MODEL_PATH = "yolo26n.pt"          # Use yolo26n.pt for real-time Jetson FPS (or yolo26s.pt for higher accuracy)
VIDEO_PATH = "video4.mp4"          # Replace with Hikvision rtsp:// URL during live demo
ROI_AREA_SQM = 150.0               # Calibrate to monitored floor area (m^2)
PIXELS_PER_METER = 80.0            # Approx. scale for calibration (adjust per camera)

# Thesis thresholds (Section 4.5.3 & 4.5.4)
WALKING_SPEED_MPS = 1.15           # Normal Filipino adult walking speed (Fidel et al.)
RUNNING_SPEED_MPS = 1.80           # Above walking speed threshold
FLOW_NOISE_K = 1.0                 # Dynamic threshold multiplier k (1.0 - 2.0)
MIN_PEOPLE_FOR_FLOW = 3            # Minimum tracked people before classifying crowd flow
FLOW_SCALE = 0.25                  # Downscale factor for faster Farneback optical flow

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30.0
frame_duration = 1.0 / fps

WINDOW_NAME = "Pipeline M1+M2 - Density & Crowd Flow"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)

# State tracking
prev_gray = None
prev_centers = {}                  # track_id -> (cx, cy)
person_speeds = {}                 # track_id -> smoothed speed in m/s

# 1-second summary buffers (keep last 5 seconds of history)
history_density = deque(maxlen=5)
history_angle = deque(maxlen=5)
frame_counter = 0
frames_per_summary = max(1, int(round(fps)))

crowd_flow_status = "Normal Crowd Flow"
median_crowd_speed = 0.0
prev_time = time.perf_counter()


def draw_label(img, lines, x, y, text_color=(255, 255, 255), bg_color=(20, 20, 20), font_scale=0.55):
    """Draws multi-line text with a solid background box for high visibility."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    padding = 5
    line_height = 20

    max_w = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines)
    box_h = line_height * len(lines) + padding * 2
    box_w = max_w + padding * 2
    top_y = max(0, y - box_h)

    cv2.rectangle(img, (x, top_y), (x + box_w, top_y + box_h), bg_color, -1)
    for i, line in enumerate(lines):
        text_y = top_y + padding + (i + 1) * line_height - 4
        cv2.putText(img, line, (x + padding, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)


def angle_diff_deg(a1, a2):
    """Smallest angular difference between two angles in degrees."""
    diff = (a1 - a2 + 180) % 360 - 180
    return abs(diff)


while cap.isOpened():
    frame_start = time.perf_counter()
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    small_w, small_h = int(w * FLOW_SCALE), int(h * FLOW_SCALE)
    gray = cv2.cvtColor(cv2.resize(frame, (small_w, small_h)), cv2.COLOR_BGR2GRAY)

    # 1. Single-Pass YOLO26 + ByteTrack (Shared by Module 1 & Module 2)
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        imgsz=640,
        conf=0.20,
        iou=0.65,
        device=0,
        verbose=False
    )

    result = results[0]
    annotated_frame = frame.copy()
    crowd_mask = np.zeros((small_h, small_w), dtype=np.uint8)

    active_ids = []
    active_speeds = []

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.int().cpu().tolist()
        ids = result.boxes.id.int().cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()

        for (x1, y1, x2, y2), track_id, conf in zip(boxes, ids, confs):
            active_ids.append(track_id)

            # Add person box to combined crowd mask (overlaps counted once)
            sx1, sy1 = int(x1 * FLOW_SCALE), int(y1 * FLOW_SCALE)
            sx2, sy2 = int(x2 * FLOW_SCALE), int(y2 * FLOW_SCALE)
            cv2.rectangle(crowd_mask, (sx1, sy1), (sx2, sy2), 255, -1)

            # Per-person speed via ByteTrack center displacement
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if track_id in prev_centers:
                px, py = prev_centers[track_id]
                dist_px = math.hypot(cx - px, cy - py)
                inst_speed = (dist_px * fps) / PIXELS_PER_METER
                prev_s = person_speeds.get(track_id, inst_speed)
                speed_mps = 0.7 * prev_s + 0.3 * inst_speed
            else:
                speed_mps = 0.0

            prev_centers[track_id] = (cx, cy)
            person_speeds[track_id] = speed_mps
            active_speeds.append(speed_mps)

            # Draw thick bright cyan box & 3-line label (ID + Conf + Speed)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 4)
            label_lines = [
                f"Person ID: {track_id}",
                f"Conf: {conf * 100:.0f}%",
                f"Speed: {speed_mps:.2f} m/s"
            ]
            draw_label(annotated_frame, label_lines, x1, y1, text_color=(255, 255, 255), bg_color=(20, 20, 20))

    # Module 1 Metrics: Count & Density
    person_count = len(set(active_ids))
    density = person_count / ROI_AREA_SQM
    median_crowd_speed = float(np.median(active_speeds)) if active_speeds else 0.0

    # 2. Module 2: Farneback Optical Flow inside the combined crowd mask
    dominant_angle = None
    direction_agreement = 1.0  # 1.0 = all moving same way, 0.0 = scattered

    if prev_gray is not None and person_count >= MIN_PEOPLE_FOR_FLOW:
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        mask_bool = crowd_mask > 0
        u = flow[..., 0][mask_bool]
        v = flow[..., 1][mask_bool]

        if u.size > 0:
            mag = np.sqrt(u**2 + v**2)

            # Dynamic noise threshold Tv = mean + k * std (Section 4.5.4)
            tv = float(np.mean(mag) + FLOW_NOISE_K * np.std(mag))
            valid = mag >= max(tv, 0.5)

            if np.any(valid):
                u_val = u[valid]
                v_val = v[valid]
                angles = np.arctan2(v_val, u_val)

                # Circular mean for main direction & direction agreement (R in [0, 1])
                mean_cos = float(np.mean(np.cos(angles)))
                mean_sin = float(np.mean(np.sin(angles)))
                direction_agreement = math.hypot(mean_cos, mean_sin)
                dominant_angle = math.degrees(math.atan2(mean_sin, mean_cos))

    prev_gray = gray
    frame_counter += 1

    # 3. Summarize & Classify Crowd Flow every 1 second (Table 4.5.3)
    if frame_counter >= frames_per_summary:
        frame_counter = 0
        history_density.append(density)
        if dominant_angle is not None:
            history_angle.append(dominant_angle)

        if person_count < MIN_PEOPLE_FOR_FLOW:
            crowd_flow_status = "Normal Crowd Flow"
        else:
            density_delta = (history_density[-1] - history_density[0]) if len(history_density) >= 3 else 0.0
            angle_shift = angle_diff_deg(history_angle[-1], history_angle[0]) if len(history_angle) >= 3 else 0.0

            is_fast = median_crowd_speed > RUNNING_SPEED_MPS
            is_aligned = direction_agreement >= 0.55
            is_scattered = direction_agreement < 0.40

            if density_delta > 0.05 and is_aligned:
                crowd_flow_status = "Crowd Surge"
            elif is_fast and is_scattered and density_delta < -0.02:
                crowd_flow_status = "Rapid Dispersal"
            elif is_fast and is_aligned:
                crowd_flow_status = "Sudden Crowd Running"
            elif angle_shift > 45.0:
                crowd_flow_status = "Directional Change"
            else:
                crowd_flow_status = "Normal Crowd Flow"

    # Calculate live processing FPS
    curr_time = time.perf_counter()
    proc_fps = 1.0 / max(curr_time - prev_time, 1e-6)
    prev_time = curr_time

    # 4. Unified Top-Left HUD
    status_color = (0, 255, 255) if crowd_flow_status == "Normal Crowd Flow" else (0, 165, 255)
    hud_lines = [
        f"FPS: {proc_fps:.1f} | Count: {person_count} | Density: {density:.2f} p/m^2 | Median Speed: {median_crowd_speed:.2f} m/s",
        f"Crowd Flow: {crowd_flow_status}"
    ]
    draw_label(annotated_frame, hud_lines, 20, 60, text_color=status_color, bg_color=(0, 0, 0), font_scale=0.75)

    cv2.imshow(WINDOW_NAME, annotated_frame)

    elapsed = time.perf_counter() - frame_start
    wait_ms = max(1, int((frame_duration - elapsed) * 1000))
    if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()