"""Train and compare car-price regression pipelines."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "car_prediction_data.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "car_price_pipeline.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create imputing/encoding/scaling transformations based on feature dtypes."""
    numeric_features = features.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [
        column for column in features.columns if column not in numeric_features
    ]

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    if not transformers:
        raise ValueError("No usable feature columns were found.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_and_compare(
    data: pd.DataFrame,
    target: str = "Selling_Price",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, str, Pipeline, int, int]:
    """Fit candidate pipelines on a train split and return holdout metrics."""
    if data.empty:
        raise ValueError("The dataset contains no rows.")
    if target not in data.columns:
        raise ValueError(
            f"Target column {target!r} was not found. "
            f"Available columns: {', '.join(map(str, data.columns))}"
        )
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    duplicate_count = int(data.duplicated().sum())
    # Remove exact duplicate records before splitting to prevent copies leaking
    # across the training and holdout sets.
    data = data.drop_duplicates().copy()
    if len(data) < 2:
        raise ValueError("At least two unique rows are required for training.")

    target_values = pd.to_numeric(data[target], errors="coerce")
    invalid_target = target_values.isna() | ~np.isfinite(target_values)
    if invalid_target.any():
        raise ValueError(
            f"Target column {target!r} contains "
            f"{int(invalid_target.sum())} missing or non-numeric value(s)."
        )

    features = data.drop(columns=[target])
    if features.shape[1] == 0:
        raise ValueError("The dataset must contain at least one feature column.")
    target_values = target_values.astype(float)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target_values,
        test_size=test_size,
        random_state=random_state,
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
    }

    results = []
    fitted_pipelines = {}
    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(x_train)),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        results.append(
            {
                "model": model_name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "R2": r2_score(y_test, predictions),
            }
        )
        fitted_pipelines[model_name] = pipeline

    scores = pd.DataFrame(results).sort_values(
        by=["RMSE", "MAE"], ascending=True, ignore_index=True
    )
    best_model_name = str(scores.iloc[0]["model"])
    return (
        scores,
        best_model_name,
        fitted_pipelines[best_model_name],
        duplicate_count,
        len(data),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare car-price regression models."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Input CSV path (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--target",
        default="Selling_Price",
        help="Target column to predict (default: Selling_Price)",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path for the winning fitted pipeline (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help=f"Path for the comparison CSV (default: {DEFAULT_METRICS_PATH})",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help=f"Fraction of data reserved for evaluation (default: {TEST_SIZE})",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed for reproducibility (default: {RANDOM_STATE})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset CSV does not exist: {args.data}")

    data = pd.read_csv(args.data)
    (
        scores,
        best_model_name,
        best_pipeline,
        duplicate_count,
        training_row_count,
    ) = train_and_compare(
        data=data,
        target=args.target,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, args.model_out)
    scores.to_csv(args.metrics_out, index=False)

    print(f"Dataset: {args.data}")
    print(f"Rows used after removing {duplicate_count} exact duplicate(s): {training_row_count}")
    print(f"Train/test split: {1 - args.test_size:.0%}/{args.test_size:.0%}")
    print(f"Random state: {args.random_state}")
    print("\nHoldout model comparison (lower MAE/RMSE and higher R² are better):")
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected by lowest RMSE: {best_model_name}")
    print(f"Fitted pipeline saved to: {args.model_out}")
    print(f"Comparison metrics saved to: {args.metrics_out}")


if __name__ == "__main__":
    main()