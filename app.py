import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from fer_preprocessing import CLASS_NAMES, face_cascade
from run_webcam import EmotionSmoother, load_fer_model, process_camera_frame


DEFAULT_MODEL_PATH = "best_fer_model.keras"


st.set_page_config(
    page_title="Nhan dien cam xuc qua camera",
    page_icon="camera",
    layout="wide",
)


@st.cache_resource(show_spinner="Dang nap model...")
def get_model(model_path):
    return load_fer_model(model_path)


def make_probability_frame(probabilities):
    if probabilities is None:
        values = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    else:
        values = np.asarray(probabilities, dtype=np.float32)
    return pd.DataFrame({
        "Cam xuc": CLASS_NAMES,
        "Xac suat": [float(value) for value in values],
    })


def open_camera_once(camera_index, width, height):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(int(camera_index), backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
            return cap
        cap.release()
    return None


def init_state():
    defaults = {
        "camera_running": False,
        "smoother": None,
        "last_frame_time": None,
        "fps": 0.0,
        "last_error": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def start_camera(smoothing_window):
    st.session_state.camera_running = True
    st.session_state.smoother = EmotionSmoother(window_size=int(smoothing_window))
    st.session_state.last_frame_time = None
    st.session_state.fps = 0.0
    st.session_state.last_error = ""


def stop_camera():
    st.session_state.camera_running = False


init_state()

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; }
    div[data-testid="stMetric"] {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        background: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Nhan dien cam xuc qua camera laptop")

with st.sidebar:
    st.header("Cau hinh")
    model_path = st.text_input("File model", DEFAULT_MODEL_PATH)
    camera_index = st.number_input("Camera index", min_value=0, max_value=5, value=0, step=1)
    confidence_threshold = st.slider("Nguong tin cay", 0.0, 1.0, 0.45, 0.05)
    smoothing_window = st.slider("Lam muot du doan", 1, 15, 5, 1)
    frame_width = st.select_slider("Do rong camera", options=[320, 480, 640, 800, 1280], value=640)
    frame_height = st.select_slider("Do cao camera", options=[240, 360, 480, 600, 720], value=480)

    col_start, col_stop = st.columns(2)
    if col_start.button("Bat camera", use_container_width=True):
        start_camera(smoothing_window)
    if col_stop.button("Dung", use_container_width=True):
        stop_camera()

    st.caption("Neu khong len hinh, thu Camera index 1 hoac cap quyen Camera cho Python/Terminal.")

if face_cascade.empty():
    st.error("Khong nap duoc Haar Cascade cua OpenCV. Hay cai dat lai opencv-python<5.")
    st.stop()

try:
    model = get_model(model_path)
except Exception as exc:
    st.error(f"Khong nap duoc model: {exc}")
    st.stop()

left, right = st.columns([2, 1], gap="large")
video_box = left.empty()

with right:
    metric_cols = st.columns(2)
    label_box = metric_cols[0].empty()
    confidence_box = metric_cols[1].empty()
    status_box = st.empty()
    chart_box = st.empty()

label_box.metric("Cam xuc", "--")
confidence_box.metric("Tin cay", "0.0%")
chart_box.bar_chart(make_probability_frame(None), x="Cam xuc", y="Xac suat", height=280)

if not st.session_state.camera_running:
    video_box.info("Nhan 'Bat camera' o thanh ben trai de bat dau nhan dien.")
    if st.session_state.last_error:
        st.warning(st.session_state.last_error)
    st.stop()

cap = open_camera_once(camera_index, frame_width, frame_height)
if cap is None or not cap.isOpened():
    st.session_state.last_error = (
        "Khong mo duoc camera. Hay thu Camera index 0/1, dong Ung dung Camera khac, "
        "hoac cap quyen Camera cho Python/Terminal trong Windows Settings."
    )
    stop_camera()
    st.rerun()

try:
    ok, frame = cap.read()
finally:
    cap.release()

if not ok or frame is None:
    st.session_state.last_error = "Khong doc duoc frame tu camera."
    stop_camera()
    st.rerun()

now = time.perf_counter()
if st.session_state.last_frame_time is not None:
    elapsed = now - st.session_state.last_frame_time
    if elapsed > 0:
        st.session_state.fps = 0.8 * st.session_state.fps + 0.2 * (1.0 / elapsed)
st.session_state.last_frame_time = now

frame, result = process_camera_frame(
    frame,
    model,
    smoother=st.session_state.smoother,
    confidence_threshold=float(confidence_threshold),
)

cv2.putText(
    frame,
    f"FPS: {st.session_state.fps:.1f}",
    (10, 28),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 220, 255),
    2,
)
cv2.putText(
    frame,
    f"Inference: {result['inference_ms']:.1f} ms",
    (10, 56),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 220, 255),
    2,
)

frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
video_box.image(frame_rgb, channels="RGB", use_container_width=True)

label = result["label"] or "Khong thay mat"
label_box.metric("Cam xuc", label)
confidence_box.metric("Tin cay", f"{result['confidence'] * 100:.1f}%")
status_box.caption(f"So khuon mat: {result['faces']} | FPS: {st.session_state.fps:.1f}")
chart_box.bar_chart(make_probability_frame(result["probabilities"]), x="Cam xuc", y="Xac suat", height=280)

time.sleep(0.03)
st.rerun()
