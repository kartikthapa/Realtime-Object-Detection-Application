import cv2
import numpy as np
from PIL import Image
import time
import os

# ── Format converters ─────────────────────────────────────────────────────────

def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """
    Convert PIL Image (RGB) → OpenCV array (BGR).
    Streamlit gives you PIL, YOLO wants BGR numpy — this bridges them.
    """
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """
    Convert OpenCV array (BGR) → PIL Image (RGB).
    Use before passing to st.image() — Streamlit expects RGB.
    """
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))


# ── FPS helpers ───────────────────────────────────────────────────────────────

class FPSCounter:
    """
    Tracks real FPS using a rolling average over the last N frames.
    More accurate than a single-frame delta, especially on variable-speed machines.

    Usage:
        fps_counter = FPSCounter(buffer_size=30)
        while capturing:
            fps_counter.tick()
            fps = fps_counter.get()
    """
    def __init__(self, buffer_size: int = 30):
        self.buffer_size = buffer_size
        self.timestamps: list[float] = []

    def tick(self):
        """Call once per frame."""
        now = time.time()
        self.timestamps.append(now)
        # Keep only the last buffer_size timestamps
        if len(self.timestamps) > self.buffer_size:
            self.timestamps.pop(0)

    def get(self) -> float:
        """Return current FPS as a float. Returns 0.0 if not enough data yet."""
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed == 0:
            return 0.0
        return round((len(self.timestamps) - 1) / elapsed, 1)


def compute_fps(prev_time: float, curr_time: float) -> float:
    """
    Simple single-frame FPS — kept for backwards compatibility with app.py.
    For video loops, prefer FPSCounter above.
    """
    elapsed = curr_time - prev_time
    return round(1.0 / elapsed, 1) if elapsed > 0 else 0.0


# ── Frame annotation helpers ──────────────────────────────────────────────────

def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """
    Overlay FPS counter on the top-left corner of a BGR frame.
    Draws a dark background rectangle so it's readable on any background.
    Modifies frame in-place and also returns it.
    """
    label = f"FPS: {fps:.1f}"
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness  = 2
    color_text = (0, 255, 0)    # green text
    color_bg   = (0, 0, 0)      # black background pill

    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    pad = 6

    # Background rectangle
    cv2.rectangle(
        frame,
        (8, 8),
        (8 + text_w + pad * 2, 8 + text_h + pad * 2 + baseline),
        color_bg,
        thickness=-1  # filled
    )

    # Text on top
    cv2.putText(
        frame,
        label,
        (8 + pad, 8 + pad + text_h),
        font,
        font_scale,
        color_text,
        thickness,
        lineType=cv2.LINE_AA
    )

    return frame


def draw_object_count(frame: np.ndarray, count: int, label: str = "objects") -> np.ndarray:
    """
    Overlay total object count on the top-right corner of a frame.
    Useful for crowd counting or PPE detection use cases.

    Args:
        frame: BGR numpy array
        count: number to display
        label: unit label e.g. "people", "cars", "objects"
    """
    text = f"{count} {label}"
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness  = 2
    color_text = (255, 255, 255)
    color_bg   = (50, 50, 200)  # dark blue

    h, w = frame.shape[:2]
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 6

    x1 = w - text_w - pad * 2 - 8
    y1 = 8
    x2 = w - 8
    y2 = 8 + text_h + pad * 2 + baseline

    cv2.rectangle(frame, (x1, y1), (x2, y2), color_bg, thickness=-1)
    cv2.putText(
        frame,
        text,
        (x1 + pad, y1 + pad + text_h),
        font,
        font_scale,
        color_text,
        thickness,
        lineType=cv2.LINE_AA
    )

    return frame


# ── Image resize helpers ──────────────────────────────────────────────────────

def resize_with_aspect(image: np.ndarray, max_width: int = 640) -> np.ndarray:
    """
    Resize image to max_width while preserving aspect ratio.
    If image is already smaller than max_width, returns it unchanged.
    """
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / w
    return cv2.resize(image, (max_width, int(h * scale)), interpolation=cv2.INTER_LINEAR)


# ── File helpers ──────────────────────────────────────────────────────────────

def save_annotated(frame: np.ndarray, output_path: str = "output.jpg") -> str:
    """
    Save an annotated BGR frame to disk.
    Creates parent directories if they don't exist.
    Returns the saved path.
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    cv2.imwrite(output_path, frame)
    return output_path


def load_image(path: str) -> np.ndarray | None:
    """
    Load an image from disk as BGR numpy array.
    Returns None (with a print warning) if path doesn't exist.
    """
    if not os.path.exists(path):
        print(f"[utils] Image not found: {path}")
        return None
    return cv2.imread(path)


# ── Confidence formatting ─────────────────────────────────────────────────────

def format_confidence(conf: float) -> str:
    """Turn 0.873 into '87.3%' for display in UI."""
    return f"{conf * 100:.1f}%"


# ── Self-test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Create a blank test image and verify all helpers run without error
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy[:] = (50, 50, 50)  # dark gray

    dummy = draw_fps(dummy, 29.4)
    dummy = draw_object_count(dummy, 3, "people")

    pil_img = cv2_to_pil(dummy)
    back    = pil_to_cv2(pil_img)

    counter = FPSCounter(buffer_size=5)
    for _ in range(6):
        time.sleep(0.016)  # simulate ~60fps
        counter.tick()
    print(f"FPSCounter test: {counter.get()} FPS (expect ~60)")

    save_annotated(dummy, "output_utils_test.jpg")
    print("All utils tests passed. Check output_utils_test.jpg")