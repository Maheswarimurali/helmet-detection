import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import streamlit as st
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"
CONF = 0.25          # minimum confidence for a detection
MAX_WIDTH = 960      # shrink large videos so CPU processing stays fast
MAX_FRAMES = 600     # about 20 seconds at 30 fps

st.set_page_config(page_title="Helmet Detection", layout="centered")
st.title("Helmet Detection for Worksite Safety")
st.write("Upload an image or a short video. The model detects **helmet** and **no_helmet**.")


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


model = load_model()


def count_classes(result):
    names = [model.names[int(c)] for c in result.boxes.cls]
    return names.count("helmet"), names.count("no_helmet")


def process_image(file_bytes):
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    result = model.predict(img, conf=CONF, verbose=False)[0]
    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    helmets, no_helmets = count_classes(result)

    st.image(annotated, caption="Detection result", use_container_width=True)
    col1, col2 = st.columns(2)
    col1.metric("Helmet", helmets)
    col2.metric("No helmet", no_helmets)


def process_video(file_bytes, suffix):
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / f"input{suffix}"
        raw_path = Path(tmp) / "raw.mp4"
        out_path = Path(tmp) / "output.mp4"
        in_path.write_bytes(file_bytes)

        cap = cv2.VideoCapture(str(in_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or MAX_FRAMES
        total = min(total, MAX_FRAMES)

        scale = min(1.0, MAX_WIDTH / w)
        out_w, out_h = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (out_w, out_h))

        progress = st.progress(0.0, text="Processing video...")
        count = 0
        max_helmets = max_no_helmets = frames_with_no_helmet = 0

        while count < MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (out_w, out_h))
            result = model.predict(frame, conf=CONF, verbose=False)[0]
            writer.write(result.plot())

            helmets, no_helmets = count_classes(result)
            max_helmets = max(max_helmets, helmets)
            max_no_helmets = max(max_no_helmets, no_helmets)
            if no_helmets > 0:
                frames_with_no_helmet += 1

            count += 1
            progress.progress(min(count / total, 1.0),
                              text=f"Processing frame {count} of about {total}")

        cap.release()
        writer.release()

        # re-encode to H.264 so the browser can play it
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg, "-y", "-i", str(raw_path), "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", str(out_path)],
            check=True, capture_output=True,
        )
        video_bytes = out_path.read_bytes()

    progress.empty()
    st.video(video_bytes)
    if count >= MAX_FRAMES:
        st.info(f"Only the first {MAX_FRAMES} frames were processed.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Frames processed", count)
    col2.metric("Max helmets in one frame", max_helmets)
    col3.metric("Frames with no-helmet", frames_with_no_helmet)
    st.caption(f"Max no-helmet detections in one frame: {max_no_helmets}")


uploaded = st.file_uploader(
    "Choose an image or video",
    type=["png", "jpg", "jpeg", "mp4", "avi", "mov"],
)

if uploaded is not None:
    data = uploaded.read()
    suffix = Path(uploaded.name).suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg"}:
        process_image(data)
    else:
        process_video(data, suffix)