"""Optional TensorFlow experiment. Install requirements-optional.txt first."""
from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, FunctionTransformer, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

from data_generation import generate_dataset, save_dataset
from transforms import safe_log_transform

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_performance.csv"
NUMERIC = ["Study_hours", "Attendance", "Sleep_hours", "Internet_usage"]
CATEGORICAL = ["Gender", "City"]


def main():
    parser = argparse.ArgumentParser(description="Train the optional neural-network model.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    if not args.data.exists():
        save_dataset(generate_dataset(), args.data)
    df = pd.read_csv(args.data)
    X = df[NUMERIC + CATEGORICAL]
    y = df["Result"].astype(str).str.strip().str.title()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(safe_log_transform, feature_names_out="one-to-one")),
        ("scale", RobustScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])

    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)
    if hasattr(X_train_ready, "toarray"):
        X_train_ready = X_train_ready.toarray()
        X_test_ready = X_test_ready.toarray()

    encoder = LabelEncoder()
    y_train_ready = encoder.fit_transform(y_train)
    y_test_ready = encoder.transform(y_test)

    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_ready.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(ROOT / "models" / "student_result_nn.keras", save_best_only=True),
    ]
    (ROOT / "models").mkdir(exist_ok=True)
    model.fit(
        X_train_ready, y_train_ready, validation_split=0.2,
        epochs=30, batch_size=256, callbacks=callbacks, verbose=1,
    )
    loss, accuracy = model.evaluate(X_test_ready, y_test_ready, verbose=0)
    predictions = (model.predict(X_test_ready, verbose=0).ravel() >= 0.5).astype(int)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(classification_report(y_test_ready, predictions, target_names=encoder.classes_))
    joblib.dump({"preprocessor": preprocessor, "label_encoder": encoder}, ROOT / "models" / "nn_preprocessing.joblib")


if __name__ == "__main__":
    main()
