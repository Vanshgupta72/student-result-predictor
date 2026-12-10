"""Train and evaluate a reproducible student-result classifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from data_generation import generate_dataset, save_dataset
from transforms import safe_log_transform

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

NUMERIC_FEATURES = ["Study_hours", "Attendance", "Sleep_hours", "Internet_usage"]
NUMERIC_LIMITS = {
    "Study_hours": (0.0, 24.0),
    "Attendance": (0.0, 100.0),
    "Sleep_hours": (0.0, 24.0),
    "Internet_usage": (0.0, 24.0),
}
TARGET = "Result"


def load_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        print("Dataset not found. Generating the synthetic dataset...")
        save_dataset(generate_dataset(), data_path)
    df = pd.read_csv(data_path)
    required = set(NUMERIC_FEATURES + [TARGET])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Dataset is empty.")

    # Match training-data constraints to the values accepted by the prediction API.
    for column, (minimum, maximum) in NUMERIC_LIMITS.items():
        original = df[column]
        numeric = pd.to_numeric(original, errors="coerce")
        malformed = original.notna() & numeric.isna()
        if malformed.any():
            raise ValueError(f"Feature '{column}' contains non-numeric values.")
        finite = numeric.dropna().to_numpy(dtype=float)
        if not np.isfinite(finite).all():
            raise ValueError(f"Feature '{column}' contains non-finite values.")
        if ((numeric.dropna() < minimum) | (numeric.dropna() > maximum)).any():
            raise ValueError(f"Feature '{column}' must be between {minimum:g} and {maximum:g}.")
        df[column] = numeric

    labels = df[TARGET]
    if labels.isna().any() or labels.astype(str).str.strip().eq("").any():
        raise ValueError("Target column 'Result' cannot contain missing or blank labels.")
    normalized = labels.astype(str).str.strip().str.title()
    if not set(normalized.unique()).issubset({"Pass", "Fail"}):
        raise ValueError("Target column 'Result' must contain only Pass and Fail.")
    if normalized.value_counts().reindex(["Pass", "Fail"], fill_value=0).min() < 2:
        raise ValueError("Dataset must contain at least two rows for each target class.")
    df[TARGET] = normalized
    return df


def build_pipeline(model_name: str) -> Pipeline:
    # log1p is applied only to non-negative numeric inputs; clipping protects
    # against accidental negative values in user-supplied data.
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log_transform", FunctionTransformer(safe_log_transform, feature_names_out="one-to-one")),
        ("scaler", RobustScaler()),
    ])
    # Demographic/proxy fields (gender and city) are intentionally excluded.
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ])

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=160, max_depth=14, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "knn": KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
    }
    if model_name not in models:
        raise ValueError(f"Unsupported model: {model_name}")
    return Pipeline([("preprocessor", preprocessor), ("classifier", models[model_name])])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the student result predictor.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to CSV dataset.")
    parser.add_argument(
        "--model", choices=["random_forest", "logistic_regression", "knn"],
        default="random_forest", help="Classifier to train (default: random_forest).",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    if not 0.05 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.05 and 0.5.")

    df = load_data(args.data)
    X = df[NUMERIC_FEATURES]
    y = df[TARGET].astype(str).str.strip().str.title()
    class_count = len(y.unique())
    test_rows = int(np.ceil(len(y) * args.test_size))
    train_rows = len(y) - test_rows
    if test_rows < class_count or train_rows < class_count:
        raise ValueError("Dataset is too small for a stratified split at this --test-size; add samples or choose a larger test set.")

    # Split raw data BEFORE fitting preprocessing to prevent data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    pipeline = build_pipeline(args.model)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "model": args.model,
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=["Fail", "Pass"]).tolist(),
        "classification_report": classification_report(y_test, predictions, zero_division=0, output_dict=True),
    }
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X_test)
        classes = list(pipeline.named_steps["classifier"].classes_)
        if "Pass" in classes:
            metrics["roc_auc"] = float(roc_auc_score((y_test == "Pass").astype(int), probabilities[:, classes.index("Pass")]))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "student_result_predictor.joblib"
    report_path = REPORT_DIR / "evaluation_metrics.json"
    joblib.dump(pipeline, model_path)
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nEvaluation")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision_weighted']:.4f}")
    print(f"Recall   : {metrics['recall_weighted']:.4f}")
    print(f"F1 score : {metrics['f1_weighted']:.4f}")
    print(f"\nSaved model : {model_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
