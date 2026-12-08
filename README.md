# Student Result Predictor

[![CI](https://github.com/Vanshgupta72/student-result-predictor/actions/workflows/python-ci.yml/badge.svg)](https://github.com/Vanshgupta72/student-result-predictor/actions/workflows/python-ci.yml)

A machine-learning project that predicts a student's academic result (`Pass` / `Fail`) from study hours, attendance, sleep hours, and internet usage.

> **Important:** The included dataset generator creates synthetic data using a rule-based target. This is a learning/demo project, not a validated educational assessment tool. Its metrics measure how well a model learns that synthetic rule and should not be interpreted as real-world student-performance accuracy.

## Features

- Reproducible synthetic dataset generation (200,000 rows by default)
- Missing-value imputation and numeric/categorical preprocessing
- Train/test split before fitting preprocessing to prevent data leakage
- Classical ML models: Random Forest (default), Logistic Regression, and KNN
- Gender and city are retained only as synthetic dataset columns and are excluded from model features
- Evaluation metrics: accuracy, precision, recall, F1, confusion matrix, and ROC-AUC when available
- Saved scikit-learn pipeline for repeatable predictions
- Optional TensorFlow neural-network experiment in a separate script
- Configurable dataset path; generated data and model artifacts are not committed to Git

## Project structure

```text
STUDENT_RESULT_PREDICTOR/
├── data/
│   └── README.md
├── models/
│   └── README.md
├── reports/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── data_generation.py
│   ├── train.py
│   ├── predict.py
│   └── train_neural_network.py
├── .gitignore
├── requirements.txt
├── requirements-optional.txt
└── README.md
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install core dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train a model

From the project root:

```bash
python src/train.py
```

If the dataset is missing, the script automatically generates `data/student_performance.csv`.

Choose another classifier:

```bash
python src/train.py --model logistic_regression
python src/train.py --model knn
```

Use a custom CSV:

```bash
python src/train.py --data path/to/your_dataset.csv
```

The trained pipeline is saved to `models/student_result_predictor.joblib` and metrics to `reports/evaluation_metrics.json`.

## Make a prediction

Train a model first, then run:

```bash
python src/predict.py --study-hours 6 --attendance 85 --sleep-hours 7 --internet-usage 3
```

The prediction script loads the complete saved preprocessing-and-model pipeline, so inference uses the same transformations as training.

## Optional neural-network experiment

TensorFlow is deliberately kept out of the core dependencies to keep installation lightweight.

```bash
pip install -r requirements-optional.txt
python src/train_neural_network.py
```

This experiment uses its own train-fitted preprocessing pipeline and saves its model and preprocessing artifacts under `models/`.

## Dataset schema

| Column | Type | Description |
|---|---|---|
| `Study_hours` | Numeric | Daily study hours |
| `Attendance` | Numeric | Attendance percentage |
| `Sleep_hours` | Numeric | Daily sleep hours |
| `Internet_usage` | Numeric | Daily internet usage hours |
| `Gender` | Categorical | Synthetic metadata; excluded from model features |
| `City` | Categorical | Synthetic metadata; excluded from model features |
| `Result` | Target | `Pass` or `Fail` |

## Methodology

1. Load or generate the data.
2. Separate features and target.
3. Split raw rows into train and test partitions using stratification.
4. Use only the four numeric academic-behaviour features; demographic and location fields are excluded.
5. Fit imputers and transformations only on the training partition through a scikit-learn `Pipeline`.
6. Train the selected classifier.
7. Evaluate on the held-out test partition.
8. Save the full pipeline and evaluation report.

## Limitations and responsible use

- The target is created by a simple rule based on study hours, attendance, and internet usage. The model can learn this rule rather than genuine academic ability.
- Gender and city remain in the synthetic CSV only; they are deliberately excluded from model training and prediction.
- Do not use predictions to make high-stakes decisions about students.
- For a meaningful real-world model, use consented, representative, privacy-protected data and evaluate fairness, calibration, and generalization.

## License

Add a license before publishing if you want others to reuse this project.
