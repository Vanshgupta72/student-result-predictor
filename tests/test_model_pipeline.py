from pathlib import Path
import sys

import pandas as pd
import pytest

# Make src/ modules importable when pytest runs from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import build_pipeline
from predict import build_prediction_input


def sample_features():
    return pd.DataFrame({
        "Study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 8, 3, 7, 1, 6, 4, 9],
        "Attendance": [40, 50, 55, 60, 65, 75, 80, 95, 45, 90, 52, 85, 35, 78, 62, 98],
        "Sleep_hours": [5, 6, 6, 7, 6, 7, 8, 8, 5, 7, 6, 8, 4, 7, 6, 8],
        "Internet_usage": [8, 7, 6, 5, 5, 4, 3, 2, 8, 2, 7, 3, 9, 4, 6, 2],
        "Gender": ["Female", "Male"] * 8,
        "City": ["Delhi", "UP", "Mumbai", "Bengaluru"] * 4,
    })


def sample_targets():
    return pd.Series(
        ["Fail", "Fail", "Fail", "Fail", "Pass", "Pass", "Pass", "Pass"] * 2
    )


def test_random_forest_pipeline_fits_and_predicts():
    features = sample_features()
    labels = sample_targets()
    pipeline = build_pipeline("random_forest")
    pipeline.fit(features, labels)

    predictions = pipeline.predict(features.iloc[:3])

    assert len(predictions) == 3
    assert set(predictions).issubset({"Pass", "Fail"})


def test_pipeline_handles_unseen_city_category():
    features = sample_features()
    labels = sample_targets()
    pipeline = build_pipeline("random_forest")
    pipeline.fit(features, labels)

    unseen = features.iloc[[0]].copy()
    unseen.loc[:, "City"] = "A new city"

    prediction = pipeline.predict(unseen)
    assert prediction[0] in {"Pass", "Fail"}



def test_model_predictions_ignore_demographic_fields():
    features = sample_features()
    labels = sample_targets()
    pipeline = build_pipeline("random_forest")
    pipeline.fit(features, labels)

    original = pipeline.predict(features.iloc[:4])
    changed = features.iloc[:4].copy()
    changed["Gender"] = ["Other", "Other", "Other", "Other"]
    changed["City"] = ["Unknown"] * 4
    assert (pipeline.predict(changed) == original).all()


def test_prediction_input_rejects_out_of_range_and_non_finite_values():
    for bad in (-1, 25, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            build_prediction_input(bad, 80, 7, 4)
    with pytest.raises(ValueError, match="Attendance"):
        build_prediction_input(5, 101, 7, 4)


def test_prediction_input_contains_only_academic_numeric_features():
    frame = build_prediction_input(5, 80, 7, 4)
    assert list(frame.columns) == [
        "Study_hours", "Attendance", "Sleep_hours", "Internet_usage"
    ]
