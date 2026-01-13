import argparse
import cv2
from app.yolo8_face import YOLOv8FaceDetector
from app.utils import save_json

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
args = parser.parse_args()

img = cv2.imread(args.image)
detector = YOLOv8FaceDetector()

detections, annotated = detector.infer(img)
save_json(detections)

cv2.imwrite("output.jpg", annotated)
print("Detections saved")
