
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os
import time

from PIL import Image
from ultralytics import YOLO
from collections import Counter
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Traffic Light Detection System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    color: #2563EB;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 16px;
    margin-bottom: 20px;
}

.stButton button {
    border-radius: 10px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🚦 Traffic Light Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'YOLO26n ONNX | Object Detection | State Classification'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 4. MODEL PATHS
# =====================================================

DETECTION_PATH = "streamlit\\models\\yolo26n.onnx"

CLASSIFICATION_PATH = "streamlit\\models\\best.onnx"


# =====================================================
# 5. LOAD MODELS
# =====================================================

@st.cache_resource
def load_models():

    if not os.path.exists(DETECTION_PATH):
        raise FileNotFoundError(
            f"Detection model not found: {DETECTION_PATH}"
        )
    

    if not os.path.exists(CLASSIFICATION_PATH):
        raise FileNotFoundError(
            f"Classification model not found: {CLASSIFICATION_PATH}"
        )

    detector = YOLO(
        DETECTION_PATH,
        task="detect"
    )

    classifier = YOLO(
        CLASSIFICATION_PATH,
        task="classify"
    )

    return detector, classifier


try:

    detector, classifier = load_models()

    st.sidebar.success(
        "Both ONNX models loaded successfully!"
    )

except Exception as e:

    st.error(f"Model Loading Error: {e}")

    st.info(
        "Check the ONNX files and model paths."
    )

    st.stop()


# =====================================================
# 6. SIDEBAR SETTINGS
# =====================================================

st.sidebar.header("⚙️ Detection Settings")

detection_conf = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)

classification_conf = st.sidebar.slider(
    "Classification Confidence",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05
)

image_size = st.sidebar.selectbox(
    "Detection Image Size",
    [320, 416, 512, 640],
    index=3
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Detection Model**

    YOLO26n ONNX

    **Classification Model**

    YOLO26n Classification ONNX
    """
)


# =====================================================
# 7. CLASS NAMES AND COLORS
# =====================================================

STATE_COLORS = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "green": (0, 255, 0)
}


def normalize_class_name(name):

    name = str(name).strip().lower()

    aliases = {
        "red": "Red",
        "red_light": "Red",
        "red light": "Red",

        "yellow": "Yellow",
        "yellow_light": "Yellow",
        "yellow light": "Yellow",

        "green": "Green",
        "green_light": "Green",
        "green light": "Green"
    }

    return aliases.get(name, name.title())


# =====================================================
# 8. CLASSIFICATION FUNCTION
# =====================================================

def classify_traffic_light(crop):

    results = classifier.predict(
        source=crop,
        verbose=False
    )

    result = results[0]

    if result.probs is None:

        return "Unknown", 0.0

    class_id = int(result.probs.top1)

    confidence = float(
        result.probs.top1conf
    )

    class_name = result.names[class_id]

    state = normalize_class_name(class_name)

    return state, confidence


# =====================================================
# 9. DETECTION + CLASSIFICATION FUNCTION
# =====================================================

def detect_traffic_lights(
    image,
    det_threshold,
    cls_threshold,
    imgsz
):

    start_time = time.perf_counter()

    # ---------------------------------
    # Object Detection
    # ---------------------------------

    results = detector.predict(
        source=image,
        conf=det_threshold,
        imgsz=imgsz,
        verbose=False
    )

    result = results[0]

    annotated = image.copy()

    detections = []

    height, width = image.shape[:2]

    # ---------------------------------
    # Process every detected object
    # ---------------------------------

    for box in result.boxes:

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        detection_conf = float(box.conf[0])

        # Keep coordinates inside image boundaries

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))

        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            continue

        # ---------------------------------
        # Crop detected traffic light
        # ---------------------------------

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # ---------------------------------
        # State Classification
        # ---------------------------------

        state, cls_conf = classify_traffic_light(crop)

        # ---------------------------------
        # Classification Confidence Check
        # ---------------------------------

        if cls_conf < cls_threshold:

            state = "Unknown"

        color = STATE_COLORS.get(
            state.lower(),
            (255, 255, 255)
        )

        # ---------------------------------
        # Draw Bounding Box
        # ---------------------------------

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = f"{state} | {cls_conf:.2f}"

        label_y = max(20, y1 - 10)

        cv2.putText(
            annotated,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        # ---------------------------------
        # Save Detection Information
        # ---------------------------------

        detections.append({

            "State": state,

            "Detection Confidence": round(
                detection_conf, 3
            ),

            "Classification Confidence": round(
                cls_conf, 3
            ),

            "X1": x1,
            "Y1": y1,
            "X2": x2,
            "Y2": y2

        })

    # ---------------------------------
    # Processing Time
    # ---------------------------------

    processing_time = (
        time.perf_counter() - start_time
    )

    return annotated, detections, processing_time


# =====================================================
# 10. STATISTICS FUNCTION
# =====================================================

def show_statistics(detections):

    counts = Counter(
        item["State"]
        for item in detections
    )

    total = len(detections)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Detected",
        total
    )

    col2.metric(
        "Red Lights 🔴",
        counts["Red"]
    )

    col3.metric(
        "Yellow Lights 🟡",
        counts["Yellow"]
    )

    col4.metric(
        "Green Lights 🟢",
        counts["Green"]
    )


# =====================================================
# 11. DETECTION TABLE
# =====================================================

def show_detection_table(detections):

    if not detections:

        st.warning(
            "No traffic lights detected."
        )

        return

    df = pd.DataFrame(detections)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 12. IMAGE INPUT
# =====================================================

def image_mode():

    st.subheader("🖼️ Image Detection")

    uploaded_file = st.file_uploader(
        "Upload a Traffic Image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_file is None:
        return

    pil_image = Image.open(
        uploaded_file
    ).convert("RGB")

    image_rgb = np.array(pil_image)

    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR
    )

    st.subheader("Original Image")

    st.image(
        image_rgb,
        use_container_width=True
    )

    if st.button(
        "🔍 Detect Traffic Lights",
        use_container_width=True
    ):

        with st.spinner(
            "Detecting and classifying traffic lights..."
        ):

            output, detections, elapsed = detect_traffic_lights(
                image_bgr,
                detection_conf,
                classification_conf,
                image_size
            )

        output_rgb = cv2.cvtColor(
            output,
            cv2.COLOR_BGR2RGB
        )

        st.success("Analysis Completed!")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Detection Result")

            st.image(
                output_rgb,
                use_container_width=True
            )

        with col2:

            st.subheader("Performance")

            st.metric(
                "Processing Time",
                f"{elapsed:.3f} sec"
            )

            st.metric(
                "Detected Objects",
                len(detections)
            )

        st.subheader("Detection Statistics")

        show_statistics(detections)

        st.subheader("Detection Details")

        show_detection_table(detections)

        # Download image

        success, buffer = cv2.imencode(
            ".jpg",
            output
        )

        if success:

            st.download_button(
                "⬇️ Download Result Image",
                buffer.tobytes(),
                "traffic_detection_result.jpg",
                "image/jpeg"
            )


# =====================================================
# 13. VIDEO INPUT
# =====================================================

def video_mode():

    st.subheader("🎥 Video Detection")

    uploaded_video = st.file_uploader(
        "Upload Traffic Video",
        type=["mp4", "avi", "mov"],
        key="video_upload"
    )

    if uploaded_video is None:
        return

    st.video(uploaded_video)

    if st.button(
        "▶️ Process Video",
        use_container_width=True
    ):

        input_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        )

        input_file.write(
            uploaded_video.getvalue()
        )

        input_file.close()

        cap = cv2.VideoCapture(
            input_file.name
        )

        if not cap.isOpened():

            st.error("Cannot open the uploaded video.")

            os.remove(input_file.name)

            return

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if fps <= 0:
            fps = 25

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        output_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        )

        output_file.close()

        writer = cv2.VideoWriter(
            output_file.name,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():

            st.error("Cannot create output video.")

            cap.release()

            os.remove(input_file.name)
            os.remove(output_file.name)

            return

        progress = st.progress(0)

        status = st.empty()

        frame_display = st.empty()

        all_detections = []

        frame_count = 0

        total_processing_time = 0

        start_time = time.perf_counter()

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            output, detections, elapsed = detect_traffic_lights(
                frame,
                detection_conf,
                classification_conf,
                image_size
            )

            writer.write(output)

            all_detections.extend(detections)

            total_processing_time += elapsed

            frame_count += 1

            if frame_count % 5 == 0:

                preview = cv2.cvtColor(
                    output,
                    cv2.COLOR_BGR2RGB
                )

                frame_display.image(
                    preview,
                    caption=f"Frame {frame_count}",
                    use_container_width=True
                )

            if total_frames > 0:

                progress.progress(
                    min(
                        frame_count / total_frames,
                        1.0
                    )
                )

            status.text(
                f"Processing frame {frame_count} / {total_frames}"
            )

        cap.release()
        writer.release()

        total_elapsed = (
            time.perf_counter() - start_time
        )

        progress.progress(1.0)

        status.success(
            "Video processing completed!"
        )

        st.subheader("Video Statistics")

        show_statistics(all_detections)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Processed Frames",
            frame_count
        )

        col2.metric(
            "Total Processing Time",
            f"{total_elapsed:.2f} sec"
        )

        col3.metric(
            "Average Processing FPS",
            f"{frame_count / total_elapsed:.2f}"
            if total_elapsed > 0 else "0"
        )

        st.subheader("Processed Video")

        with open(output_file.name, "rb") as f:

            video_bytes = f.read()

        st.video(video_bytes)

        st.download_button(
            "⬇️ Download Processed Video",
            video_bytes,
            "processed_traffic_video.mp4",
            "video/mp4"
        )

        st.subheader("All Detection Results")

        show_detection_table(all_detections)

        # Cleanup

        os.remove(input_file.name)
        os.remove(output_file.name)


# =====================================================
# 14. WEBCAM INPUT
# =====================================================

def webcam_mode():

    st.subheader("📷 Live Webcam Detection")

    st.write(
        "Allow camera access to start live detection."
    )

    class TrafficLightTransformer(VideoTransformerBase):

        def transform(self, frame):

            image = frame.to_ndarray(
                format="bgr24"
            )

            output, _, _ = detect_traffic_lights(
                image,
                detection_conf,
                classification_conf,
                image_size
            )

            return output

    webrtc_streamer(
        key="traffic-light-webcam",

        video_transformer_factory=TrafficLightTransformer,

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        async_processing=True
    )


# =====================================================
# 15. MAIN APPLICATION
# =====================================================

mode = st.radio(
    "Choose Input Type",
    [
        "Image",
        "Video",
        "Webcam"
    ],
    horizontal=True
)

st.divider()

if mode == "Image":

    image_mode()

elif mode == "Video":

    video_mode()

elif mode == "Webcam":

    webcam_mode()


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.markdown("""
<center>

**Traffic Light Detection & Classification System**

YOLO26n ONNX | OpenCV | Streamlit

AI & Machine Learning Project

</center>
""", unsafe_allow_html=True)
