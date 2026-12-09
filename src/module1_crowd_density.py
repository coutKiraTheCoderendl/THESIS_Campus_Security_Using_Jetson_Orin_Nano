import time
import cv2
from ultralytics import YOLO

MODEL_PATH = "yolo26s.pt"   # change either yolo26n.pt or yolo26s.pt
VIDEO_PATH = "video4.mp4"
ROI_AREA_SQM = 150.0

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30.0
frame_duration = 1.0 / fps  # Target time per frame in seconds

WINDOW_NAME = "Module 1 - Crowd Counting & Density"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)


def draw_label(img, lines, x, y, text_color=(255, 255, 255), bg_color=(0, 0, 0), font_scale=0.55):
    """Draws multi-line text with a solid background box for high visibility."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    padding = 5
    line_height = 20

    # Calculate background box size
    max_w = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines)
    box_h = line_height * len(lines) + padding * 2
    box_w = max_w + padding * 2

    # Keep label inside the top edge of the frame
    top_y = max(0, y - box_h)

    cv2.rectangle(img, (x, top_y), (x + box_w, top_y + box_h), bg_color, -1)

    for i, line in enumerate(lines):
        text_y = top_y + padding + (i + 1) * line_height - 4
        cv2.putText(img, line, (x + padding, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)


prev_time = time.perf_counter()

while cap.isOpened():
    frame_start = time.perf_counter()

    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        imgsz=1280,   # Higher resolution for distant/small people
        conf=0.20,
        iou=0.65,
        device=0,
        verbose=False
    )

    result = results[0]
    annotated_frame = frame.copy()
    track_ids = []

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.int().cpu().tolist()
        ids = result.boxes.id.int().cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()

        for (x1, y1, x2, y2), track_id, conf in zip(boxes, ids, confs):
            track_ids.append(track_id)

            # Draw bounding box (bright cyan)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 4)

            # Draw two-line label with dark background
            label_lines = [
                f"Person ID: {track_id}",
                f"Conf: {conf * 100:.0f}%"
            ]
            draw_label(annotated_frame, label_lines, x1, y1, text_color=(255, 255, 255), bg_color=(20, 20, 20))

    person_count = len(set(track_ids))
    density = person_count / ROI_AREA_SQM

    # Calculate live processing FPS
    curr_time = time.perf_counter()
    proc_fps = 1.0 / max(curr_time - prev_time, 1e-6)
    prev_time = curr_time

    # Top-left HUD with dark background and bright yellow text
    hud_lines = [f"FPS: {proc_fps:.1f} | Count: {person_count} | Density: {density:.2f} p/m^2"]
    draw_label(annotated_frame, hud_lines, 20, 50, text_color=(0, 255, 255), bg_color=(0, 0, 0), font_scale=0.8)

    cv2.imshow(WINDOW_NAME, annotated_frame)

    # Dynamic delay to match the video's original playback speed
    elapsed = time.perf_counter() - frame_start
    wait_ms = max(1, int((frame_duration - elapsed) * 1000))
    if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()