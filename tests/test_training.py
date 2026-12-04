import numpy as np
import pandas as pd

from ml.train import train_and_compare


def test_training_compares_models_and_accepts_unseen_categories():
    rows = [
        {
            "Year": 2000 + index % 20,
            "Present_Price": float(index + 1),
            "Fuel_Type": "Petrol" if index % 2 else "Diesel",
            "Selling_Price": float(index * 0.7 + 1),
        }
        for index in range(40)
    ]
    rows.append(rows[0].copy())
    data = pd.DataFrame(rows)

    scores, best_name, best_pipeline, duplicate_count, row_count = train_and_compare(
        data,
        random_state=7,
    )

    assert set(scores["model"]) == {
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }
    assert scores["RMSE"].is_monotonic_increasing
    assert best_name == scores.iloc[0]["model"]
    assert duplicate_count == 1
    assert row_count == 40

    prediction = best_pipeline.predict(
        pd.DataFrame(
            [{"Year": 2022, "Present_Price": np.nan, "Fuel_Type": "Electric"}]
        )
    )
    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()


def test_training_rejects_missing_target_values():
    data = pd.DataFrame(
        {
            "feature": [1, 2, 3],
            "Selling_Price": [1.0, np.nan, 3.0],
        }
    )

    try:
        train_and_compare(data)
    except ValueError as error:
        assert "missing or non-numeric" in str(error)
    else:
        raise AssertionError("Expected missing target values to be rejected.")
