import os

from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class PipelineConfig:
    player_detection_model_id: str = (
        "basketball-player-detection-3-ycjdo/4"
    )

    jersey_recognition_model_id: str = (
        "basketball-jersey-numbers-ocr/3"
    )

    court_detection_model_id: str = (
        "basketball-court-detection-2/14"
    )

    detection_confidence: float = 0.5

    device: str = "cuda"

    @property
    def roboflow_api_key(self):
        return os.getenv("ROBOFLOW_API_KEY")

    @property
    def hf_token(self):
        return os.getenv("HF_TOKEN")