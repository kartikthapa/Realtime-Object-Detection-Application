import streamlit as st
import cv2
import time
import numpy as np
from PIL import Image
import tempfile
import os

from detector import detect_image, detect_video_frame, count_by_class, filter_by_class, get_available_classes
from utils import pil_to_cv2, cv2_to_pil, draw_fps, draw_object_count, FPSCounter, format_confidence, save_annotated

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Object Detection App",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .detection-badge {
        background-color: #1e3a5f;
        color: #7eb8f7;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 13px;
        font-weight: 500;
        margin: 3px 2px;
        display: inline-block;
    }
    .stat-card {
        background-color: #0e1117;
        border: 1px solid #2a2a3d;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .section-label {
        font-size: 11px;
        font-weight: 600;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Object Detection")
    st.caption("YOLOv8 · Built by Kartik Thapa")
    st.divider()

    st.markdown('<p class="section-label">Input Source</p>', unsafe_allow_html=True)
    mode = st.radio(
        "Input source",
        ["📷  Image", "🎬  Video", "📹  Webcam"],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown('<p class="section-label">Detection Settings</p>', unsafe_allow_html=True)

    confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Detections below this score are ignored"
    )

    all_classes = get_available_classes()
    filter_mode = st.toggle("Filter by class", value=False)

    selected_classes = []
    if filter_mode:
        selected_classes = st.multiselect(
            "Show only these classes",
            options=all_classes,
            default=["person", "car", "truck"],
            help="Leave empty to show all classes"
        )

    st.divider()

    save_output = st.toggle("Save annotated output", value=False)

    st.divider()
    st.markdown('<p class="section-label">Model Info</p>', unsafe_allow_html=True)
    st.markdown("**Model:** YOLOv8n (nano)")
    st.markdown("**Classes:** 80 COCO objects")
    st.markdown("**Framework:** Ultralytics")


# ── Helper: apply class filter if active ─────────────────────────────────────
def maybe_filter(detections):
    if filter_mode and selected_classes:
        return filter_by_class(detections, selected_classes)
    return detections


# ── Helper: render detection summary ─────────────────────────────────────────
def render_detection_summary(detections: list, location=st.sidebar):
    """Renders per-class detection counts into sidebar or any container."""
    counts = count_by_class(detections)
    if not counts:
        location.info("No objects detected.")
        return

    location.markdown('<p class="section-label">Detections</p>', unsafe_allow_html=True)

    # Badges for all detected classes
    badges_html = " ".join(
        f'<span class="detection-badge">{label} &nbsp;<b>{count}</b></span>'
        for label, count in counts.items()
    )
    location.markdown(badges_html, unsafe_allow_html=True)
    location.caption(f"Total: {len(detections)} objects across {len(counts)} classes")


# ── Helper: render detailed detection table ───────────────────────────────────
def render_detection_table(detections: list):
    """Renders an expandable table of every individual detection."""
    if not detections:
        return
    with st.expander(f"View all {len(detections)} detections", expanded=False):
        rows = []
        for i, d in enumerate(detections, 1):
            rows.append({
                "#": i,
                "Class": d["label"],
                "Confidence": format_confidence(d["confidence"]),
                "Bounding Box": str(d.get("bbox", "N/A"))
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODE 1 — IMAGE
# ══════════════════════════════════════════════════════════════════════════════
if mode == "📷  Image":
    st.header("Image Detection")
    st.caption("Upload a JPG, PNG, or JPEG image and run YOLOv8 detection on it.")

    uploaded = st.file_uploader(
        "Drop an image here",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if not uploaded:
        st.info("Upload an image using the file picker above to get started.")

        # Show sample hint
        with st.expander("Don't have a test image?"):
            st.code("curl -L https://ultralytics.com/images/bus.jpg -o assets/sample.jpg", language="bash")
            st.caption("Then upload assets/sample.jpg — it has people, a bus, and works great with YOLO.")
    else:
        pil_img  = Image.open(uploaded).convert("RGB")
        cv2_img  = pil_to_cv2(pil_img)
        h, w     = cv2_img.shape[:2]

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            st.markdown("**Original**")
            st.image(pil_img, use_column_width=True)
            st.caption(f"{w} × {h} px · {uploaded.size / 1024:.1f} KB")

        # Run detection
        with st.spinner("Running YOLOv8 detection…"):
            start = time.time()
            annotated, detections = detect_image(cv2_img, confidence)
            elapsed = time.time() - start

        detections = maybe_filter(detections)

        with col2:
            st.markdown(f"**Detected — {len(detections)} objects** &nbsp;`{elapsed*1000:.0f}ms`", unsafe_allow_html=True)
            st.image(cv2_to_pil(annotated), use_column_width=True)

            if save_output:
                path = save_annotated(annotated, "output/annotated_image.jpg")
                st.caption(f"Saved to `{path}`")

        # Summary + table
        render_detection_summary(detections)
        render_detection_table(detections)

        # Download annotated image
        st.divider()
        annotated_pil = cv2_to_pil(annotated)
        import io
        buf = io.BytesIO()
        annotated_pil.save(buf, format="JPEG")
        st.download_button(
            label="⬇️ Download annotated image",
            data=buf.getvalue(),
            file_name="detected_output.jpg",
            mime="image/jpeg"
        )


# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 — VIDEO
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "🎬  Video":
    st.header("Video Detection")
    st.caption("Upload a video file. Detection runs on every 3rd frame for speed.")

    uploaded_vid = st.file_uploader(
        "Drop a video here",
        type=["mp4", "avi", "mov"],
        label_visibility="collapsed"
    )

    if not uploaded_vid:
        st.info("Upload a video file to get started. MP4 works best.")
    else:
        # Write to a temp file — OpenCV needs a file path, not a buffer
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_vid.read())
            tmp_path = tmp.name

        cap          = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps   = cap.get(cv2.CAP_PROP_FPS)
        vid_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        st.info(f"Video: **{total_frames} frames** · **{source_fps:.0f} FPS** · {vid_w}×{vid_h}px — processing every 3rd frame")

        col_vid, col_stats = st.columns([3, 1], gap="medium")

        with col_vid:
            stframe   = st.empty()
        with col_stats:
            fps_display   = st.empty()
            count_display = st.empty()
            class_display = st.empty()

        progress   = st.progress(0, text="Starting…")
        stop_btn   = st.button("⏹ Stop", type="secondary")

        fps_counter    = FPSCounter(buffer_size=30)
        frame_idx      = 0
        all_detections = []

        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            fps_counter.tick()

            # Only run detection every 3rd frame
            if frame_idx % 3 == 0:
                annotated, detections = detect_video_frame(frame, confidence)
                detections = maybe_filter(detections)
                all_detections.extend(detections)

                fps_val = fps_counter.get()
                annotated = draw_fps(annotated, fps_val)

                person_count = sum(1 for d in detections if d["label"] == "person")
                if person_count > 0:
                    annotated = draw_object_count(annotated, person_count, "people")

                stframe.image(cv2_to_pil(annotated), use_column_width=True)

                # Live stats panel
                fps_display.metric("FPS", fps_val)
                count_display.metric("Objects this frame", len(detections))

                if detections:
                    counts = count_by_class(detections)
                    class_display.markdown(
                        "\n".join(f"- **{k}**: {v}" for k, v in counts.items())
                    )

            pct = frame_idx / total_frames
            progress.progress(min(pct, 1.0), text=f"Frame {frame_idx} / {total_frames}")

        cap.release()
        os.unlink(tmp_path)  # clean up temp file
        progress.progress(1.0, text="Done!")
        st.success(f"Finished. Processed {frame_idx} frames.")

        # Overall summary
        if all_detections:
            st.divider()
            st.subheader("Full video summary")
            overall_counts = count_by_class(all_detections)
            summary_cols = st.columns(min(len(overall_counts), 5))
            for i, (label, count) in enumerate(overall_counts.items()):
                with summary_cols[i % len(summary_cols)]:
                    st.metric(label=label, value=count)


# ══════════════════════════════════════════════════════════════════════════════
# MODE 3 — WEBCAM
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "📹  Webcam":
    st.header("Live Webcam Detection")
    st.caption("Opens a native OpenCV window. Press **Q** in that window to stop.")

    st.warning(
        "**Note:** Webcam mode opens an OpenCV window on your local machine — "
        "it won't work on Streamlit Cloud. Use image/video mode for deployed demos.",
        icon="⚠️"
    )

    col_btn, col_info = st.columns([1, 3])

    with col_btn:
        start_btn = st.button("▶ Start webcam", type="primary", use_container_width=True)

    with col_info:
        st.caption("Make sure your webcam is not in use by another app (Zoom, Teams, etc.)")

    if start_btn:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error(
                "Could not access webcam. "
                "Check it's connected and no other app is using it."
            )
        else:
            st.success("Webcam opened. Switch to the OpenCV window and press **Q** to stop.")

            fps_counter    = FPSCounter(buffer_size=30)
            session_counts = {}

            while True:
                ret, frame = cap.read()
                if not ret:
                    st.error("Lost webcam feed.")
                    break

                fps_counter.tick()
                annotated, detections = detect_video_frame(frame, confidence)
                detections = maybe_filter(detections)

                fps_val  = fps_counter.get()
                annotated = draw_fps(annotated, fps_val)

                if detections:
                    counts = count_by_class(detections)
                    for k, v in counts.items():
                        session_counts[k] = session_counts.get(k, 0) + v
                    top_label = max(counts, key=counts.get)
                    annotated = draw_object_count(annotated, counts[top_label], top_label)

                cv2.imshow("YOLOv8 Detection — press Q to quit", annotated)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            cap.release()
            cv2.destroyAllWindows()

            st.success("Session ended.")

            if session_counts:
                st.subheader("Session summary")
                cols = st.columns(min(len(session_counts), 5))
                for i, (label, count) in enumerate(session_counts.items()):
                    with cols[i % len(session_counts)]:
                        st.metric(label=label, value=count)