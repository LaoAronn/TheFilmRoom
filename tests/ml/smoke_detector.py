import cv2

from ml.config import PipelineConfig
from ml.detection.detector import PlayerDetector


def main():
    config = PipelineConfig()
    detector = PlayerDetector(config)

    cap = cv2.VideoCapture("data/raw/input.mp4")
    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError("Could not read video")

    detections = detector.detect(frame)

    print(detections)


if __name__ == "__main__":
    main()