import streamlit as st
import cv2
import numpy as np
from app.yolo8_face import YOLOv8FaceDetector

st.title("🧑 YOLOv8 Face Detection")

detector = YOLOv8FaceDetector()
file = st.file_uploader("Upload Image", type=["jpg", "png"])

if file:
    img = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(img, cv2.IMREAD_COLOR)

    detections, annotated = detector.infer(frame)

    st.image(annotated, channels="BGR")
    st.json(detections)
