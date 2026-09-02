"""
SmartFlow: AI Traffic Brain - core logic (single approach / one direction prototype)

Pipeline:
  video -> frames -> YOLOv8 detect + track vehicles -> keep vehicles inside the
  queue zone (ROI) near the stop line -> count the WAITING ones.
"""
from collections import defaultdict, deque

import cv2
import numpy as np

# COCO class ids that YOLOv8 knows -> vehicle names
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

COLORS = {  # BGR
    "waiting": (0, 200, 0),    # green  : vehicle waiting in the queue zone
    "moving": (0, 215, 255),   # yellow : vehicle inside zone but moving
    "outside": (160, 160, 160),  # grey   : vehicle outside the zone
}


def roi_from_fractions(frame_w, frame_h, x1, y1, x2, y2):
    """Rectangle ROI given as fractions (0-1) of the frame -> polygon points."""
    pts = [
        (x1 * frame_w, y1 * frame_h),
        (x2 * frame_w, y1 * frame_h),
        (x2 * frame_w, y2 * frame_h),
        (x1 * frame_w, y2 * frame_h),
    ]
    return np.array(pts, dtype=np.int32)


def resize_keep_aspect(frame, max_width=960):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)))


def draw_roi(frame, roi, alpha=0.18):
    overlay = frame.copy()
    cv2.fillPoly(overlay, [roi], (255, 120, 0))
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.polylines(frame, [roi], True, (255, 120, 0), 2)
    return frame


def process_video(
    video_path,
    roi_frac=(0.0, 0.45, 1.0, 0.95),
    model_name="yolov8n.pt",
    conf=0.35,
    waiting_only=True,
    still_ratio=0.30,
    max_width=960,
    model=None,
):
    from ultralytics import YOLO

    model = model or YOLO(model_name)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    roi = None
    history = defaultdict(lambda: deque(maxlen=max(2, int(fps))))  # id -> recent centres
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_keep_aspect(frame, max_width)
        h, w = frame.shape[:2]
        if roi is None:
            roi = roi_from_fractions(w, h, *roi_frac)

        t = frame_idx / fps
        result = model.track(
            frame,
            persist=True,
            conf=conf,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False,
            tracker="bytetrack.yaml",
        )[0]

        draw_roi(frame, roi)
        in_zone = 0
        waiting = 0

        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            clses = boxes.cls.cpu().numpy().astype(int)
            ids = (
                boxes.id.cpu().numpy().astype(int)
                if boxes.id is not None
                else np.arange(len(xyxy)) + 100000
            )
            for (x1, y1, x2, y2), cls, tid in zip(xyxy, clses, ids):
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                size = max(x2 - x1, y2 - y1)
                history[tid].append((cx, cy))

                inside = cv2.pointPolygonTest(roi, (float(cx), float(cy)), False) >= 0
                is_still = False
                hist = history[tid]
                if len(hist) == hist.maxlen:
                    moved = np.hypot(hist[-1][0] - hist[0][0], hist[-1][1] - hist[0][1])
                    is_still = moved < still_ratio * size

                if inside:
                    in_zone += 1
                    if is_still or not waiting_only:
                        waiting += 1
                        state = "waiting"
                    else:
                        state = "moving"
                else:
                    state = "outside"

                color = COLORS[state]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"{VEHICLE_CLASSES.get(cls, 'veh')} #{tid}" if boxes.id is not None else VEHICLE_CLASSES.get(cls, "veh")
                cv2.putText(frame, label, (int(x1), max(15, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        frame_idx += 1
        yield {
            "frame": frame, "t": t, "total_in_zone": in_zone, "waiting": waiting,
            "progress": min(1.0, frame_idx / total_frames),
        }

    cap.release()
