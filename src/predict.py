"""Load a trained pipeline and predict a student's result."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "student_result_predictor.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Pass/Fail for one student.")
    parser.add_argument("--study-hours", type=float, required=True)
    parser.add_argument("--attendance", type=float, required=True)
    parser.add_argument("--sleep-hours", type=float, required=True)
    parser.add_argument("--internet-usage", type=float, required=True)
    parser.add_argument("--gender", choices=["Male", "Female"], required=True)
    parser.add_argument("--city", choices=["Delhi", "UP", "Mumbai", "Bengaluru"], required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError("Trained model not found. Run `python src/train.py` first.")

    sample = pd.DataFrame([{
        "Study_hours": args.study_hours,
        "Attendance": args.attendance,
        "Sleep_hours": args.sleep_hours,
        "Internet_usage": args.internet_usage,
        "Gender": args.gender,
        "City": args.city,
    }])
    pipeline = joblib.load(args.model)
    prediction = pipeline.predict(sample)[0]
    print(f"Predicted result: {prediction}")
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(sample)[0]
        classes = list(pipeline.named_steps["classifier"].classes_)
        if prediction in classes:
            print(f"Confidence estimate: {probabilities[classes.index(prediction)]:.2%}")


if __name__ == "__main__":
    main()
