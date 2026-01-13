import time
import cv2
import json

def draw_fps(frame, start_time):
    fps = 1 / (time.time() - start_time)
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )
    return frame

def save_json(detections, path="output.json"):
    with open(path, "w") as f:
        json.dump(detections, f, indent=2)
