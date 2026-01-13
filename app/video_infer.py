import cv2, time
from yolo8_face import YOLOv8FaceDetector
from utils import draw_fps

cap = cv2.VideoCapture(0)
detector = YOLOv8FaceDetector()

while cap.isOpened():
    start = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    detections, annotated = detector.infer(frame)
    annotated = draw_fps(annotated, start)

    cv2.imshow("YOLOv8 Face Detection", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
