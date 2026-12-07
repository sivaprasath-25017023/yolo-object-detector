import csv
import hashlib
import io
import os
import threading
from collections import Counter
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
config_root = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime")))
(config_root / "Ultralytics").mkdir(parents=True, exist_ok=True)
from ultralytics import YOLO
from ultralytics.utils import ASSETS

MODEL_PATH = ROOT / "yolo11n.pt"
MAX_PIXELS = 24_000_000
CSV_COLUMNS = ("class", "confidence", "x_min", "y_min", "x_max", "y_max")

st.set_page_config(page_title="Object Detection Studio", page_icon="🎯", layout="wide")


@st.cache_resource(show_spinner=False)
def load_detector(device):
    return YOLO(str(MODEL_PATH)).to(device), threading.Lock()


def open_image(data):
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Choose an image with at most 24 megapixels.")
        return ImageOps.exif_transpose(source).convert("RGB")


def detect(image, threshold, query, device):
    model, lock = load_detector(device)
    with lock:
        class_ids = [class_id for class_id, name in model.names.items() if query in name.casefold()]
        if not class_ids:
            raise ValueError(f"No COCO class matches {query!r}.")
        result = model.predict(
            source=image, conf=threshold, iou=0.45, imgsz=640,
            classes=class_ids if query else None, device=device, verbose=False,
        )[0]
    rows = []
    for class_id, confidence, coords in zip(
        result.boxes.cls.cpu().tolist(),
        result.boxes.conf.cpu().tolist(),
        result.boxes.xyxy.cpu().tolist(),
    ):
        rows.append({
            "class": result.names[int(class_id)],
            "confidence": round(confidence, 4),
            **dict(zip(CSV_COLUMNS[2:], (round(value, 1) for value in coords))),
        })
    annotated = Image.fromarray(result.plot()[:, :, ::-1].copy())
    return annotated, sorted(rows, key=lambda row: row["confidence"], reverse=True), result.speed


def export_csv(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


device = "cuda:0" if torch.cuda.is_available() else "cpu"
device_label = "NVIDIA CUDA" if device == "cuda:0" else "CPU"

st.title("Object Detection Studio")
st.caption("Find and label objects in a photo with YOLO11n.")

controls, workspace = st.columns([1, 2.5], gap="large")
with controls:
    with st.container(border=True):
        st.subheader("Image source")
        source = st.radio("Source", ("Upload an image", "Use sample image"), label_visibility="collapsed")
        upload = None
        if source == "Upload an image":
            upload = st.file_uploader(
                "Choose a JPG, PNG, or WebP image",
                type=["jpg", "jpeg", "png", "webp"],
            )
        else:
            st.caption("Street scene from the Ultralytics sample assets.")

        st.subheader("Detection settings")
        threshold = st.slider("Confidence threshold", 0.10, 0.95, 0.25, 0.05)
        query = st.text_input("Find a class (optional)", placeholder="For example, bus").strip().casefold()
        run = st.button("Detect objects", type="primary", width="stretch",
                        disabled=upload is None and source == "Upload an image")

    with st.container(border=True):
        st.caption("INFERENCE ENGINE")
        st.markdown(f"**YOLO11n** · COCO 80 · {device_label}")
        if device == "cuda:0":
            st.caption(torch.cuda.get_device_name(0))

with workspace:
    if upload is None and source == "Upload an image":
        with st.container(border=True):
            st.subheader("Detection workspace")
            st.info("Upload a photo or choose the sample image to get started.")
        st.stop()

    try:
        data = upload.getvalue() if upload is not None else (ASSETS / "bus.jpg").read_bytes()
        original = open_image(data)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        st.error(f"Could not open the image. {error}")
        st.stop()

    signature = (hashlib.sha256(data).hexdigest(), threshold, query, device)
    if run:
        st.session_state.pop("detection_result", None)
        try:
            with st.spinner("Detecting objects…"):
                st.session_state.detection_result = (signature, *detect(original, threshold, query, device))
        except ValueError as error:
            st.error(str(error))
        except (RuntimeError, OSError) as error:
            st.error(f"Detection failed. Check the model download and PyTorch installation. {error}")

    result = st.session_state.get("detection_result")
    if result is None or result[0] != signature:
        st.subheader("Image preview")
        st.image(original, width=420)
        st.stop()

    _, annotated, rows, speed = result
    counts = Counter(row["class"] for row in rows)
    objects, classes, inference = st.columns(3)
    objects.metric("Objects", len(rows))
    classes.metric("Distinct classes", len(counts))
    inference.metric("Model inference", f"{speed['inference']:.0f} ms")
    if not rows:
        st.info("No objects met this confidence threshold. Try lowering it.")

    original_col, detected_col = st.columns(2)
    with original_col:
        st.subheader("Original")
        st.image(original, width="stretch")
    with detected_col:
        st.subheader("Detected objects")
        st.image(annotated, width="stretch")

    with st.expander("Detection details and downloads", expanded=True):
        if rows:
            st.caption(" · ".join(f"{count} × {label}" for label, count in counts.most_common()))
            st.dataframe(rows, hide_index=True, width="stretch")
        png = io.BytesIO()
        annotated.save(png, format="PNG")
        csv_col, png_col = st.columns(2)
        csv_col.download_button("Download CSV", export_csv(rows), "detections.csv", "text/csv")
        png_col.download_button("Download annotated image", png.getvalue(), "annotated.png", "image/png")
