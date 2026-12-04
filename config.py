import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


class Config:
    MODEL_PATH = os.environ.get(
        "CAR_PRICE_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "car_price_pipeline.joblib"),
    )