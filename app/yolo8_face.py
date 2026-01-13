from ultralytics import YOLO
import os

class YOLOv8FaceDetector:
    def __init__(self, model_path="models/yolov8_face.pt"):
        if os.path.exists(model_path):
            self.model = YOLO(model_path)
        else:
            self.model = YOLO("yolov8n.pt")

    def infer(self, frame, conf=0.5, iou=0.5):
        results = self.model(frame, conf=conf, iou=iou)
        detections = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            score = float(box.conf[0])

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": round(score, 3)
            })

        return detections, results[0].plot()
