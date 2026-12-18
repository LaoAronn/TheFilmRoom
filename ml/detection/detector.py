from inference import get_model
import supervision as sv

from ml.config import PipelineConfig


class PlayerDetector:

    def __init__(self, config: PipelineConfig):
        self.config = config

        self.model = get_model(
            model_id=config.player_detection_model_id,
            api_key=config.roboflow_api_key
        )

    def detect(self, frame):
        result = self.model.infer(
            frame,
            confidence=self.config.detection_confidence
        )[0]

        return sv.Detections.from_inference(result)