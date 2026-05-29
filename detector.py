import cv2
import numpy as np
from ultralytics import YOLO
import logging

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Load model once at import time ────────────────────────────────────────────
# yolov8n = nano (fastest, smallest) — good for dev and CPU machines
# swap to yolov8s.pt / yolov8m.pt for better accuracy if you have a GPU
try:
    model = YOLO("yolov8n.pt")
    CLASS_NAMES = model.names  # {0: 'person', 1: 'bicycle', ...} — 80 COCO classes
    logger.info(f"Model loaded successfully. {len(CLASS_NAMES)} classes available.")
except Exception as e:
    logger.error(f"Failed to load YOLO model: {e}")
    raise


# ── Core detection function ───────────────────────────────────────────────────
def detect_image(image: np.ndarray, confidence: float = 0.5) -> tuple[np.ndarray, list[dict]]:
    """
    Run YOLOv8 detection on a single image.

    Args:
        image:      BGR numpy array (standard OpenCV format)
        confidence: minimum confidence score to include a detection (0.0 – 1.0)

    Returns:
        annotated:  BGR numpy array with bounding boxes + labels drawn on it
        detections: list of dicts, one per detected object:
                    {
                        "label":      str   — class name e.g. "person"
                        "confidence": float — e.g. 0.87
                        "bbox":       (x1, y1, x2, y2) in pixels
                        "class_id":   int   — COCO class index
                    }
    """
    if image is None or image.size == 0:
        logger.warning("detect_image received an empty or None image.")
        return image, []

    try:
        results = model.predict(image, conf=confidence, verbose=False)
    except Exception as e:
        logger.error(f"Model inference failed: {e}")
        return image, []

    result = results[0]
    annotated = result.plot()  # draws boxes, labels, confidence scores onto a copy

    detections = []
    for box in result.boxes:
        class_id   = int(box.cls[0])
        conf_score = round(float(box.conf[0]), 3)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "label":      CLASS_NAMES[class_id],
            "confidence": conf_score,
            "bbox":       (x1, y1, x2, y2),
            "class_id":   class_id,
        })

    logger.debug(f"detect_image → {len(detections)} objects found.")
    return annotated, detections


# ── Video frame detection ─────────────────────────────────────────────────────
def detect_video_frame(frame: np.ndarray, confidence: float = 0.5) -> tuple[np.ndarray, list[dict]]:
    """
    Detection optimised for video — resizes large frames before inference
    so you get higher FPS without meaningfully losing accuracy.

    Args:
        frame:      BGR numpy array (a single video frame from OpenCV)
        confidence: minimum confidence threshold

    Returns:
        annotated:  frame with boxes drawn, scaled back to original resolution
        detections: same structure as detect_image (no bbox since frame is resized)
    """
    if frame is None or frame.size == 0:
        logger.warning("detect_video_frame received an empty frame.")
        return frame, []

    h, w = frame.shape[:2]
    scale = 1.0

    # Resize down to max 640px wide — YOLO's native input size, no accuracy loss
    if w > 640:
        scale = 640 / w
        frame_input = cv2.resize(frame, (640, int(h * scale)))
    else:
        frame_input = frame

    try:
        results = model.predict(frame_input, conf=confidence, verbose=False)
    except Exception as e:
        logger.error(f"Video frame inference failed: {e}")
        return frame, []

    annotated_small = results[0].plot()

    # Scale annotated frame back up so it matches the original display size
    if scale < 1.0:
        annotated = cv2.resize(annotated_small, (w, h))
    else:
        annotated = annotated_small

    detections = []
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        detections.append({
            "label":      CLASS_NAMES[class_id],
            "confidence": round(float(box.conf[0]), 3),
            "class_id":   class_id,
        })

    return annotated, detections


# ── Helper: count detections by class ────────────────────────────────────────
def count_by_class(detections: list[dict]) -> dict[str, int]:
    """
    Summarise a detections list into per-class counts.

    Example:
        [{"label": "person"}, {"label": "person"}, {"label": "car"}]
        → {"person": 2, "car": 1}
    """
    counts: dict[str, int] = {}
    for d in detections:
        label = d["label"]
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))  # alphabetical order


# ── Helper: filter detections by class name ───────────────────────────────────
def filter_by_class(detections: list[dict], class_names: list[str]) -> list[dict]:
    """
    Return only detections whose label is in class_names.

    Useful if you only care about e.g. ['person', 'car'] and want to
    ignore the other 78 COCO classes.

    Example:
        filter_by_class(detections, ["person", "car"])
    """
    target = set(class_names)
    return [d for d in detections if d["label"] in target]


# ── Helper: get all available class names ────────────────────────────────────
def get_available_classes() -> list[str]:
    """Return sorted list of all 80 COCO class names the model can detect."""
    return sorted(CLASS_NAMES.values())


# ── Quick local test — run this file directly to verify everything works ──────
if __name__ == "__main__":
    import sys

    print("Available classes:", get_available_classes())

    # If you pass an image path as argument: python detector.py assets/sample.jpg
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        img = cv2.imread(img_path)

        if img is None:
            print(f"Could not read image at: {img_path}")
            sys.exit(1)

        annotated, detections = detect_image(img, confidence=0.5)
        counts = count_by_class(detections)

        print(f"\nDetected {len(detections)} objects:")
        for label, count in counts.items():
            print(f"  {label}: {count}")

        cv2.imwrite("output_test.jpg", annotated)
        print("\nAnnotated image saved to output_test.jpg")
    else:
        print("\nUsage: python detector.py assets/sample.jpg")
        print("Or import this module into app.py — all functions are ready.")