from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app import create_app


def make_test_app():
    features = pd.DataFrame(
        {
            "Car_Name": ["sedan", "hatch", "sedan", "wagon", "hatch", "wagon"],
            "Year": [2010, 2012, 2014, 2016, 2011, 2015],
            "Present_Price": [5.0, 6.0, 7.0, 8.0, 4.0, 9.0],
            "Kms_Driven": [30000, 25000, 20000, 15000, 40000, 12000],
            "Fuel_Type": ["Petrol", "Diesel", "Petrol", "CNG", "Diesel", "Petrol"],
            "Seller_Type": [
                "Dealer",
                "Individual",
                "Dealer",
                "Individual",
                "Dealer",
                "Dealer",
            ],
            "Transmission": [
                "Manual",
                "Automatic",
                "Manual",
                "Manual",
                "Automatic",
                "Manual",
            ],
            "Owner": [0, 1, 0, 2, 1, 0],
        }
    )
    numeric = ["Year", "Present_Price", "Kms_Driven", "Owner"]
    categorical = ["Car_Name", "Fuel_Type", "Seller_Type", "Transmission"]
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    pipeline = Pipeline(
        [("preprocessor", preprocessor), ("regressor", LinearRegression())]
    )
    pipeline.fit(features, np.array([2.0, 2.5, 3.0, 3.5, 1.8, 4.0]))
    return create_app({"TESTING": True, "PREDICTION_PIPELINE": pipeline})


def valid_form(**overrides):
    values = {
        "Car_Name": "sedan",
        "Year": "2015",
        "Present_Price": "7.5",
        "Kms_Driven": "24000",
        "Fuel_Type": "Petrol",
        "Seller_Type": "Dealer",
        "Transmission": "Manual",
        "Owner": "0",
    }
    values.update(overrides)
    return values


def test_home_form_and_prediction_result_routes():
    client = make_test_app().test_client()

    assert client.get("/").status_code == 200
    assert client.get("/about").status_code == 200
    form_response = client.get("/predict")
    assert form_response.status_code == 200
    assert b'name="Present_Price"' in form_response.data

    response = client.post("/result", data=valid_form())
    assert response.status_code == 200
    assert b"Estimated selling price" in response.data
    assert b"Your vehicle" in response.data


def test_prediction_rejects_invalid_values_without_calling_model():
    client = make_test_app().test_client()

    response = client.post(
        "/result",
        data=valid_form(
            Car_Name="unknown",
            Year=str(date.today().year + 1),
            Present_Price="nan",
            Kms_Driven="-1",
            Owner="0.5",
        ),
    )

    assert response.status_code == 400
    assert b"Please correct the highlighted fields" in response.data
    assert b"Choose a value from the available options" in response.data
    assert b"Enter a finite price greater than zero" in response.data


def test_joblib_model_artifact_loads_and_serves_prediction(tmp_path):
    pipeline = make_test_app().extensions["prediction_pipeline"]
    model_path = tmp_path / "car_price_pipeline.joblib"
    joblib.dump(pipeline, model_path)

    app = create_app({"TESTING": True, "MODEL_PATH": str(model_path)})
    response = app.test_client().post("/result", data=valid_form())

    assert response.status_code == 200
    assert b"Estimated selling price" in response.data
    assert list(app.extensions["prediction_pipeline"].feature_names_in_) == [
        "Car_Name",
        "Year",
        "Present_Price",
        "Kms_Driven",
        "Fuel_Type",
        "Seller_Type",
        "Transmission",
        "Owner",
    ]


def test_prediction_receives_features_in_expected_order(monkeypatch):
    app = make_test_app()
    pipeline = app.extensions["prediction_pipeline"]
    captured = {}

    def predict(features):
        captured["columns"] = list(features.columns)
        captured["row"] = features.iloc[0].to_dict()
        return np.array([3.14])

    monkeypatch.setattr(pipeline, "predict", predict)
    response = app.test_client().post("/result", data=valid_form())

    assert response.status_code == 200
    assert captured["columns"] == [
        "Car_Name",
        "Year",
        "Present_Price",
        "Kms_Driven",
        "Fuel_Type",
        "Seller_Type",
        "Transmission",
        "Owner",
    ]
    assert captured["row"]["Car_Name"] == "sedan"
    assert captured["row"]["Year"] == 2015
    assert captured["row"]["Present_Price"] == 7.5
    assert b"3.14" in response.data


def test_missing_model_artifact_has_actionable_startup_error(tmp_path):
    missing_model = tmp_path / "missing.joblib"

    try:
        create_app({"MODEL_PATH": str(missing_model)})
    except FileNotFoundError as error:
        assert "Train it first" in str(error)
    else:
        raise AssertionError("Expected missing model to stop app startup.")


def test_prediction_pipeline_failure_returns_clear_server_error(monkeypatch):
    app = make_test_app()
    pipeline = app.extensions["prediction_pipeline"]

    def fail_prediction(_features):
        raise ValueError("model failure")

    monkeypatch.setattr(pipeline, "predict", fail_prediction)
    response = app.test_client().post("/result", data=valid_form())

    assert response.status_code == 500
    assert b"The prediction could not be calculated" in response.data