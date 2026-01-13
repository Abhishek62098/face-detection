import cv2
from yolo8_face import YOLOv8FaceDetector
from utils import save_json

detector = YOLOv8FaceDetector()

img = cv2.imread("test.jpg")
detections, annotated = detector.infer(img)

print(detections)
save_json(detections)

cv2.imwrite("output.jpg", annotated)
