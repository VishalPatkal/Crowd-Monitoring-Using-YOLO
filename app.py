
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os

from ultralytics import YOLO

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="AI Crowd Monitoring",
    page_icon="👥",
    layout="wide"
)

st.title("AI-Based Crowd Detection & Monitoring")
st.caption("Powered by YOLO11m and ByteTrack")

# -------------------------------
# LOAD MODEL
# -------------------------------

@st.cache_resource
def load_model():
    return YOLO("yolo11m.pt")

model = load_model()

# -------------------------------
# SIDEBAR SETTINGS
# -------------------------------

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.05, 0.90, 0.20, 0.05
)

image_size = st.sidebar.selectbox(
    "Image Resolution",
    [640, 960, 1280, 1536],
    index=2
)

low_limit = st.sidebar.number_input(
    "Low Crowd Maximum", min_value=1, value=5
)

medium_limit = st.sidebar.number_input(
    "Medium Crowd Maximum",
    min_value=low_limit, value=15
)

# -------------------------------
# CROWD CLASSIFICATION
# -------------------------------

def crowd_level(count):

    if count <= low_limit:
        return "LOW"

    elif count <= medium_limit:
        return "MEDIUM"

    return "HIGH"


# -------------------------------
# DENSITY CALCULATION
# -------------------------------

def calculate_density(boxes, width, height):

    grid = np.zeros((3, 3), dtype=int)

    for box in boxes:

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Bottom centre of bounding box
        cx = (x1 + x2) / 2
        cy = y2

        col = min(2, int(cx / (width / 3)))
        row = min(2, int(cy / (height / 3)))

        grid[row, col] += 1

    return grid


# -------------------------------
# DRAW DENSITY HEATMAP
# -------------------------------

def create_heatmap(frame, grid):

    height, width = frame.shape[:2]

    heatmap = np.zeros((height, width), dtype=np.uint8)

    for row in range(3):

        for col in range(3):

            x1 = int(col * width / 3)
            x2 = int((col + 1) * width / 3)

            y1 = int(row * height / 3)
            y2 = int((row + 1) * height / 3)

            heatmap[y1:y2, x1:x2] = grid[row, col]

    heatmap = cv2.normalize(
        heatmap, None, 0, 255, cv2.NORM_MINMAX
    )

    colored = cv2.applyColorMap(
        heatmap, cv2.COLORMAP_JET
    )

    return cv2.addWeighted(
        frame, 0.55, colored, 0.45, 0
    )


# -------------------------------
# DETECTION FUNCTION
# -------------------------------

def detect_people(frame):

    results = model.predict(
        source=frame,
        imgsz=image_size,
        conf=confidence,
        iou=0.5,
        classes=[0],
        augment=True,
        verbose=False
    )

    result = results[0]

    count = len(result.boxes)

    annotated = result.plot()

    h, w = frame.shape[:2]

    density = calculate_density(
        result.boxes, w, h
    )

    heatmap = create_heatmap(
        frame, density
    )

    return annotated, heatmap, count, density


# -------------------------------
# INPUT SELECTION
# -------------------------------

option = st.radio(
    "Select Input",
    ["Image Detection", "Video Monitoring"],
    horizontal=True
)

uploaded_file = st.file_uploader(
    "Upload image or video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
)


# =================================================
# IMAGE DETECTION
# =================================================

if uploaded_file and option == "Image Detection":

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes, cv2.IMREAD_COLOR
    )

    if image is not None:

        annotated, heatmap, count, density = detect_people(image)

        st.subheader("Detection Results")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption="YOLO11m Detection",
                use_container_width=True
            )

        st.divider()

        st.subheader("Crowd Statistics")

        a, b, c = st.columns(3)

        a.metric("People Detected", count)

        b.metric(
            "Crowd Level",
            crowd_level(count)
        )

        b = density.max()

        c.metric("Highest Regional Count", int(b))

        st.subheader("Regional Density Heatmap")

        st.image(
            cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB),
            use_container_width=True
        )

        st.write("Regional People Distribution")

        st.dataframe(
            pd.DataFrame(
                density,
                index=["Top", "Middle", "Bottom"],
                columns=["Left", "Center", "Right"]
            ),
            use_container_width=True
        )

    else:
        st.error("Unable to read the uploaded image.")


# =================================================
# VIDEO MONITORING
# =================================================

elif uploaded_file and option == "Video Monitoring":

    suffix = os.path.splitext(uploaded_file.name)[1]

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix
    ) as temp:

        temp.write(uploaded_file.getvalue())
        video_path = temp.name

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        st.error("Unable to open video.")

        os.remove(video_path)

    else:

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        output_path = tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        ).name

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        st.subheader("Live Video Analysis")

        progress = st.progress(0)

        status = st.empty()

        preview = st.empty()

        max_people = 0

        frame_count = 0

        density_history = []

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            results = model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                imgsz=image_size,
                conf=confidence,
                iou=0.5,
                classes=[0],
                verbose=False
            )

            result = results[0]

            count = len(result.boxes)

            max_people = max(
                max_people, count
            )

            annotated = result.plot()

            # Tracking IDs
            if result.boxes.id is not None:

                ids = result.boxes.id.int().tolist()

                tracked_people = len(set(ids))

            else:

                tracked_people = 0

            # Density
            density = calculate_density(
                result.boxes, width, height
            )

            density_history.append(density)

            cv2.putText(
                annotated,
                f"People: {count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            writer.write(annotated)

            frame_count += 1

            if total_frames > 0:

                progress.progress(
                    min(frame_count / total_frames, 1.0)
                )

            status.write(
                f"Frame: {frame_count} | "
                f"Detected: {count} | "
                f"Tracked IDs: {tracked_people}"
            )

            # Preview every few frames
            if frame_count % 10 == 0:

                preview.image(
                    cv2.cvtColor(
                        annotated, cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )

        cap.release()
        writer.release()

        st.success("Video analysis completed!")

        st.subheader("Video Statistics")

        a, b, c = st.columns(3)

        a.metric(
            "Maximum Crowd Count",
            max_people
        )

        b.metric(
            "Peak Crowd Level",
            crowd_level(max_people)
        )

        c.metric(
            "Frames Processed",
            frame_count
        )

        # Average frame-wise crowd count
        st.info(
            "Maximum count is the peak number of detections "
            "in one frame, not unique people over the video."
        )

        st.subheader("Processed Video")

        st.video(output_path)

        with open(output_path, "rb") as f:

            st.download_button(
                "Download Processed Video",
                f,
                file_name="crowd_monitoring_output.mp4",
                mime="video/mp4"
            )

        # Average regional density
        if density_history:

            avg_density = np.mean(
                density_history, axis=0
            )

            st.subheader("Average Regional Crowd Distribution")

            st.dataframe(
                pd.DataFrame(
                    np.round(avg_density, 2),
                    index=["Top", "Middle", "Bottom"],
                    columns=["Left", "Center", "Right"]
                ),
                use_container_width=True
            )

        os.remove(video_path)
        os.remove(output_path)
