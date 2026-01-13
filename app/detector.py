from ultralytics import YOLO

class FaceDetector:
    def __init__(self, model_path="models/yolov8_face.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame, conf=0.5):
        results = self.model(frame, conf=conf)
        detections = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            score = float(box.conf[0])
            detections.append({
                "bbox": [x1, y1, x2, y2],
                "score": round(score, 3)
            })

        return detections, results[0].plot()
