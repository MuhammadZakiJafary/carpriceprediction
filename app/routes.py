from datetime import date
import math

import pandas as pd
from flask import (
    Blueprint,
    current_app,
    render_template,
    request,
)


main = Blueprint("main", __name__)
FEATURE_ORDER = (
    "Car_Name",
    "Year",
    "Present_Price",
    "Kms_Driven",
    "Fuel_Type",
    "Seller_Type",
    "Transmission",
    "Owner",
)
CATEGORICAL_FIELDS = ("Car_Name", "Fuel_Type", "Seller_Type", "Transmission")


@main.get("/")
def home():
    return render_template("home.html")


@main.get("/about")
def about():
    return render_template("about.html")


@main.get("/predict")
def prediction_form():
    return render_template(
        "predict.html",
        choices=current_app.extensions["prediction_choices"],
        values={},
        errors={},
        error_message=None,
        current_year=date.today().year,
    )


@main.post("/result")
def prediction_result():
    choices = current_app.extensions["prediction_choices"]
    values, errors = _validate_form(request.form, choices)
    if errors:
        return (
            render_template(
                "predict.html",
                choices=choices,
                values=request.form,
                errors=errors,
                error_message="Please correct the highlighted fields.",
                current_year=date.today().year,
            ),
            400,
        )

    try:
        model_input = pd.DataFrame([values], columns=FEATURE_ORDER)
        prediction = float(
            current_app.extensions["prediction_pipeline"].predict(model_input)[0]
        )
        if not math.isfinite(prediction):
            raise ValueError("The model returned a non-finite prediction.")
    except (TypeError, ValueError, FloatingPointError):
        current_app.logger.exception("The prediction pipeline failed.")
        return (
            render_template(
                "predict.html",
                choices=choices,
                values=request.form,
                errors={},
                error_message=(
                    "The prediction could not be calculated. Please try again "
                    "or contact the application administrator."
                ),
                current_year=date.today().year,
            ),
            500,
        )

    return render_template(
        "result.html",
        prediction=prediction,
        inputs=values,
    )


def _validate_form(form, choices: dict[str, list[str]]) -> tuple[dict, dict[str, str]]:
    values = {}
    errors = {}

    for field in CATEGORICAL_FIELDS:
        value = form.get(field, "")
        if value not in choices.get(field, []):
            errors[field] = "Choose a value from the available options."
        else:
            values[field] = value

    for field in ("Year", "Kms_Driven", "Owner"):
        raw_value = form.get(field, "").strip()
        try:
            value = int(raw_value)
        except ValueError:
            errors[field] = "Enter a whole number."
            continue

        if field == "Year" and not 1900 <= value <= date.today().year:
            errors[field] = f"Enter a year between 1900 and {date.today().year}."
        elif field != "Year" and value < 0:
            errors[field] = "Enter zero or a positive whole number."
        else:
            values[field] = value

    raw_price = form.get("Present_Price", "").strip()
    try:
        price = float(raw_price)
        if not math.isfinite(price) or price <= 0:
            raise ValueError
    except ValueError:
        errors["Present_Price"] = "Enter a finite price greater than zero."
    else:
        values["Present_Price"] = price

    return values, errors