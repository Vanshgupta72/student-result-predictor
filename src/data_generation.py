"""Generate a reproducible synthetic student-performance dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate_dataset(n_samples: int = 200_000, random_state: int = 42) -> pd.DataFrame:
    """Create synthetic student records and a rule-based Pass/Fail target."""
    rng = np.random.default_rng(random_state)

    study_hours = np.abs(rng.normal(5, 2, n_samples))
    attendance = rng.integers(40, 100, n_samples).astype(float)
    sleep_hours = np.abs(rng.normal(7, 1.5, n_samples))
    internet_usage = np.abs(rng.normal(4, 2, n_samples))
    gender = rng.choice(["Male", "Female"], n_samples)
    city = rng.choice(["Delhi", "UP", "Mumbai", "Bengaluru"], n_samples)

    result = np.where(
        (study_hours > 5) & (attendance > 60) & (internet_usage < 5),
        "Pass",
        "Fail",
    )

    df = pd.DataFrame({
        "Study_hours": study_hours,
        "Attendance": attendance,
        "Sleep_hours": sleep_hours,
        "Internet_usage": internet_usage,
        "Gender": gender,
        "City": city,
        "Result": result,
    })

    # Add a small, controlled amount of missing data and unusual values.
    study_missing = rng.choice(df.index, size=max(1, int(n_samples * 0.00005)), replace=False)
    attendance_missing = rng.choice(df.index, size=max(1, int(n_samples * 0.00015)), replace=False)
    df.loc[study_missing, "Study_hours"] = np.nan
    df.loc[attendance_missing, "Attendance"] = np.nan

    outlier_count = min(5, n_samples)
    outlier_rows = rng.choice(df.index, size=outlier_count, replace=False)
    # Keep injected boundary outliers within the same valid range enforced by training.
    df.loc[outlier_rows, "Study_hours"] = rng.choice(
        [0.0, 24.0], size=outlier_count
    )
    return df


def save_dataset(df: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    output = save_dataset(generate_dataset(), project_root / "data" / "student_performance.csv")
    print(f"Dataset created: {output}")
