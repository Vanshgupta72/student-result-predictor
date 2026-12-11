from pathlib import Path
import sys

import pandas as pd
import pytest

# Make src/ modules importable when pytest runs from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import build_pipeline, load_data
from predict import build_prediction_input
from data_generation import generate_dataset, save_dataset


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



def test_load_data_rejects_non_numeric_training_feature(tmp_path):
    frame = pd.DataFrame({
        "Study_hours": ["five"], "Attendance": [80],
        "Sleep_hours": [7], "Internet_usage": [4],
        "Result": ["Pass"],
    })
    # Add a second row per class so class-count validation is not the failure reason.
    frame = pd.concat([frame, pd.DataFrame({
        "Study_hours": [6, 3, 4], "Attendance": [85, 50, 60],
        "Sleep_hours": [7, 6, 8], "Internet_usage": [3, 8, 5],
        "Result": ["Pass", "Fail", "Fail"],
    })], ignore_index=True)
    path = tmp_path / "invalid.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-numeric"):
        load_data(path)


@pytest.mark.parametrize("column,value", [
    ("Study_hours", 25), ("Attendance", 101),
    ("Sleep_hours", -1), ("Internet_usage", float("inf")),
])
def test_load_data_rejects_out_of_range_or_non_finite_features(tmp_path, column, value):
    frame = pd.DataFrame({
        "Study_hours": [2, 3, 4, 5], "Attendance": [60, 70, 80, 90],
        "Sleep_hours": [6, 7, 8, 7], "Internet_usage": [3, 4, 5, 6],
        "Result": ["Fail", "Fail", "Pass", "Pass"],
    })
    frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value
    path = tmp_path / "invalid.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_data(path)


def test_load_data_allows_missing_numeric_values_for_pipeline_imputation(tmp_path):
    frame = pd.DataFrame({
        "Study_hours": [2, None, 4, 5], "Attendance": [60, 70, 80, 90],
        "Sleep_hours": [6, 7, 8, 7], "Internet_usage": [3, 4, 5, 6],
        "Result": ["Fail", "Fail", "Pass", "Pass"],
    })
    path = tmp_path / "valid.csv"
    frame.to_csv(path, index=False)
    loaded = load_data(path)
    assert pd.isna(loaded.loc[1, "Study_hours"])
    assert set(loaded["Result"]) == {"Pass", "Fail"}



def test_generated_dataset_passes_training_data_validation(tmp_path):
    generated = generate_dataset(n_samples=2_000, random_state=7)
    dataset_path = save_dataset(generated, tmp_path / "generated.csv")

    loaded = load_data(dataset_path)

    assert len(loaded) == 2_000
    assert loaded["Study_hours"].dropna().between(0, 24).all()
    assert set(loaded["Result"]) == {"Pass", "Fail"}
