import streamlit as st
from ultralytics import YOLO
import cv2
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode
import av
import tempfile
import os

st.set_page_config(page_title="YOLOv8 Segmentation", layout="wide")
st.title("YOLOv8 Segmentation Web App 🖌️")

# Load YOLOv8 segmentation model
model = YOLO("yolov8n-seg.pt")

# -------------------------
# Transformer for Webcam
# -------------------------
class SegmentationTransformer(VideoTransformerBase):
    def transform(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        results = model(img, verbose=False)
        annotated_frame = results[0].plot()
        return av.VideoFrame.from_ndarray(annotated_frame, format="bgr24")

# -------------------------
# Mode Selection
# -------------------------
mode = st.radio("Select Mode", ["Webcam", "Upload Video"])

# -------------------------
# Webcam Mode
# -------------------------
if mode == "Webcam":
    webrtc_streamer(
        key="segmentation-webcam",
        mode=WebRtcMode.SENDRECV,
        video_transformer_factory=SegmentationTransformer,
        media_stream_constraints={"video": True, "audio": False},
        async_transform=True,
    )

# -------------------------
# Video Upload Mode
# -------------------------
elif mode == "Upload Video":
    uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        # Save uploaded video temporarily
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        video_path = tfile.name

        cap = cv2.VideoCapture(video_path)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Resize for faster processing
            frame = cv2.resize(frame, (640, 480))

            # YOLOv8 segmentation inference
            results = model(frame, verbose=False)
            annotated_frame = results[0].plot()

            # Convert BGR to RGB for Streamlit
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            stframe.image(annotated_frame, channels="RGB")

        cap.release()
        os.remove(video_path)
        st.success("Video processing completed!")