"""Load a trained pipeline and predict a student's result."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "student_result_predictor.joblib"

NUMERIC_LIMITS = {
    "Study_hours": (0.0, 24.0),
    "Attendance": (0.0, 100.0),
    "Sleep_hours": (0.0, 24.0),
    "Internet_usage": (0.0, 24.0),
}


def build_prediction_input(study_hours, attendance, sleep_hours, internet_usage):
    """Validate user-controlled inputs and build the model feature row."""
    values = {
        "Study_hours": study_hours,
        "Attendance": attendance,
        "Sleep_hours": sleep_hours,
        "Internet_usage": internet_usage,
    }
    cleaned = {}
    for name, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric.") from None
        minimum, maximum = NUMERIC_LIMITS[name]
        if not np.isfinite(number) or not minimum <= number <= maximum:
            raise ValueError(f"{name} must be a finite value between {minimum:g} and {maximum:g}.")
        cleaned[name] = number
    return pd.DataFrame([cleaned])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Pass/Fail from academic-behaviour inputs.")
    parser.add_argument("--study-hours", type=float, required=True)
    parser.add_argument("--attendance", type=float, required=True)
    parser.add_argument("--sleep-hours", type=float, required=True)
    parser.add_argument("--internet-usage", type=float, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError("Trained model not found. Run python src/train.py first.")

    sample = build_prediction_input(
        args.study_hours, args.attendance, args.sleep_hours, args.internet_usage
    )
    pipeline = joblib.load(args.model)
    prediction = pipeline.predict(sample)[0]
    print(f"Predicted result: {prediction}")
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(sample)[0]
        classes = list(pipeline.named_steps["classifier"].classes_)
        if prediction in classes:
            print(f"Model confidence estimate: {probabilities[classes.index(prediction)]:.2%}")


if __name__ == "__main__":
    main()
