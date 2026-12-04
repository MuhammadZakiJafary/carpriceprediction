"""Flask application factory."""

from pathlib import Path

import joblib
from flask import Flask

from config import Config


EXPECTED_FEATURES = {
    "Car_Name",
    "Year",
    "Present_Price",
    "Kms_Driven",
    "Fuel_Type",
    "Seller_Type",
    "Transmission",
    "Owner",
}


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    pipeline = app.config.get("PREDICTION_PIPELINE")
    if pipeline is None:
        model_path = Path(app.config["MODEL_PATH"])
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. "
                "Train it first with `python -m ml.train`."
            )
        pipeline = joblib.load(model_path)

    if not callable(getattr(pipeline, "predict", None)):
        raise TypeError("The loaded model artifact does not provide predict().")
    model_features = set(getattr(pipeline, "feature_names_in_", ()))
    if model_features != EXPECTED_FEATURES:
        raise ValueError(
            "The trained pipeline feature schema does not match the application "
            f"form. Expected: {sorted(EXPECTED_FEATURES)}; "
            f"received: {sorted(model_features)}."
        )

    app.extensions["prediction_pipeline"] = pipeline
    app.extensions["prediction_choices"] = _get_prediction_choices(pipeline)

    from app.routes import main

    app.register_blueprint(main)
    return app


def _get_prediction_choices(pipeline) -> dict[str, list[str]]:
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        categorical_pipeline = preprocessor.named_transformers_["categorical"]
        encoder = categorical_pipeline.named_steps["onehot"]
        categorical_columns = next(
            columns
            for name, _, columns in preprocessor.transformers_
            if name == "categorical"
        )
    except (AttributeError, KeyError, StopIteration, TypeError) as error:
        raise ValueError(
            "The trained pipeline must contain the expected categorical "
            "one-hot preprocessing step."
        ) from error

    return {
        column: [str(value) for value in categories]
        for column, categories in zip(categorical_columns, encoder.categories_)
    }