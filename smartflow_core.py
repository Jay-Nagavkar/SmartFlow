"""
SmartFlow: AI Traffic Brain - core logic (single approach / one direction prototype)

Pipeline:
  video -> frames -> YOLOv8 detect vehicles -> keep vehicles inside the
  queue zone (ROI) near the stop line.
"""
import cv2
import numpy as np

# COCO class ids that YOLOv8 knows -> vehicle names
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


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
        result = model.predict(
            frame,
            conf=conf,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False,
        )[0]

        draw_roi(frame, roi)
        in_zone = 0

        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            clses = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), cls in zip(xyxy, clses):
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                inside = cv2.pointPolygonTest(roi, (float(cx), float(cy)), False) >= 0
                if inside:
                    in_zone += 1
                color = (0, 200, 0) if inside else (160, 160, 160)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = VEHICLE_CLASSES.get(cls, "veh")
                cv2.putText(frame, label, (int(x1), max(15, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        frame_idx += 1
        yield {
            "frame": frame, "t": t, "total_in_zone": in_zone,
            "progress": min(1.0, frame_idx / total_frames),
        }

    cap.release()
