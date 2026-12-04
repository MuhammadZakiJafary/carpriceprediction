# Car Price Prediction

## Train and compare regression models

Put the dataset at `data/raw/car_prediction_data.csv`, or pass another CSV path:

```powershell
python -m ml.train --data "C:\path\to\car_prediction_data.csv"
```

The script uses a reproducible 80/20 train-test split, fits preprocessing only
on the training data, and compares Linear Regression, Decision Tree, Random
Forest, and Gradient Boosting using MAE, RMSE, and R². Exact duplicate rows are
excluded in memory before splitting; the input CSV is not changed.

The winning full preprocessing-and-prediction pipeline is selected by lowest
holdout RMSE and saved to `models/car_price_pipeline.joblib`. The comparison
table is saved to `reports/model_comparison.csv`. Paths, target column, test
fraction, and random seed can be changed with `--help`.

Only load Joblib files from trusted sources because loading them can execute
arbitrary code.

Scikit-learn is pinned to 1.6.1 to match the serialized model artifact; after
changing this version, retrain and save the pipeline in the new environment.

## Run the Flask application

From the project directory, create and activate a virtual environment and
install dependencies (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If `models/car_price_pipeline.joblib` is not present, train it first. Either
place the CSV at `data/raw/car_prediction_data.csv` and run:

```powershell
python -m ml.train
```

or pass the CSV's path explicitly:

```powershell
python -m ml.train --data "C:\path\to\car_prediction_data.csv"
```

Then start the local web app:

```powershell
python run.py
```

Open `http://127.0.0.1:5000`. The home page is `/`, the form is `/predict`,
and its POST request sends the validated vehicle details to `/result`;
`/about` describes the model and its limitations. The form uses the dataset's
supported features: car model, year, present price, kilometres driven, fuel,
seller type, transmission, and previous owners. To load a model artifact from
another location, set `$env:CAR_PRICE_MODEL_PATH` before starting Flask.

The home and About page photography is served by Unsplash, so those images
require an internet connection.