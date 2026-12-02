import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from student_model import FEATURES, MODEL_PATH, REPORT_PATH, transform, valid_value


SEED = 47
INTERVAL_LEVEL = 0.90
GRADES = [[90, "A"], [80, "B"], [70, "C"], [60, "D"], [0, "F"]]
TARGET = "finalScore"


def simulated_data(rows):
    rng = np.random.default_rng(SEED)
    preparation = rng.normal(0, 1, rows)
    hours = np.clip(rng.gamma(3.5, 2.55, rows) + 1.0 * preparation, 0, 40).round(1)
    attendance = np.clip(79 + 6 * preparation + rng.normal(0, 10, rows), 30, 100).round(1)
    previous = np.clip(70 + 9 * preparation + rng.normal(0, 9, rows), 15, 100).round(1)
    assignments = np.clip(75 + 6 * preparation + rng.normal(0, 11, rows), 15, 100).round(1)
    quizzes = np.clip(73 + 8 * preparation + rng.normal(0, 9, rows), 10, 100).round(1)
    practice = np.clip(rng.poisson(np.clip(2 + 0.3 * preparation, 0.25, None)), 0, 10)
    target = (69 + 6.4 * (np.log1p(hours) - np.log1p(8)) + 0.28 * (attendance - 79)
              + 0.31 * (previous - 70) + 0.17 * (assignments - 75) + 0.14 * (quizzes - 73)
              + 2.3 * (np.log1p(practice) - np.log1p(2))
              + 0.011 * (attendance - 79) * np.minimum(hours - 8, 12) + rng.normal(0, 5.5, rows))
    return np.column_stack((hours, attendance, previous, assignments, quizzes, practice)), np.clip(target, 0, 100).round(1)


def read_csv(path):
    columns = (*FEATURES, {"key": TARGET, "label": "Final score", "max": 100})
    keys = [column["key"] for column in columns]
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if sorted(reader.fieldnames or []) != sorted(keys):
            raise ValueError(f"CSV must contain exactly these columns: {', '.join(keys)}.")
        for line, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Unexpected extra values on CSV line {line}.")
            values = []
            for column in columns:
                try:
                    value = float(row[column["key"]])
                except (TypeError, ValueError):
                    value = None
                if not valid_value(value, column):
                    raise ValueError(f'Invalid {column["key"]} on CSV line {line}.')
                values.append(value)
            rows.append(values)
    if len(rows) < 200:
        raise ValueError("Use at least 200 complete rows, with one row per student.")
    data = np.array(rows)
    if np.ptp(data[:, -1]) == 0:
        raise ValueError("Final scores must vary across students.")
    return data[:, :-1], data[:, -1]


def train(inputs, scores, data_kind):
    features = np.array([[transform(value, feature) for value, feature in zip(row, FEATURES)] for row in inputs])
    train_inputs, holdout_inputs, train_scores, holdout_scores = train_test_split(
        features, scores, test_size=0.40, random_state=SEED)
    calibration_inputs, test_inputs, calibration_scores, test_scores = train_test_split(
        holdout_inputs, holdout_scores, test_size=0.50, random_state=SEED)

    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=5))
    pipeline.fit(train_inputs, train_scores)
    scaler, estimator = pipeline.steps[0][1], pipeline.steps[1][1]
    calibration_errors = np.sort(np.abs(calibration_scores - np.clip(pipeline.predict(calibration_inputs), 0, 100)))
    rank = math.ceil((len(calibration_errors) + 1) * INTERVAL_LEVEL)
    radius = float(calibration_errors[rank - 1])

    model = {
        "dataKind": data_kind,
        "features": [dict(feature, reference=float(reference), weight=float(weight))
                     for feature, reference, weight in zip(FEATURES, scaler.mean_, estimator.coef_ / scaler.scale_)],
        "referenceScore": float(estimator.intercept_),
        "interval": {"level": INTERVAL_LEVEL, "radius": radius},
        "grades": GRADES,
    }
    model["version"] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:12]

    test_predictions = np.clip(pipeline.predict(test_inputs), 0, 100)
    test_errors = abs(test_scores - test_predictions)
    baseline = np.repeat(train_scores.mean(), len(test_scores))
    metrics = {"mae": mean_absolute_error(test_scores, test_predictions),
               "rmse": root_mean_squared_error(test_scores, test_predictions),
               "r2": r2_score(test_scores, test_predictions) if np.ptp(test_scores) else None,
               "coverage": np.mean(test_errors <= radius),
               "baselineMae": mean_absolute_error(test_scores, baseline)}
    report = {
        "modelVersion": model["version"], "dataKind": data_kind, "algorithm": "Ridge regression",
        "rows": len(scores), "split": {"train": len(train_scores), "calibration": len(calibration_scores), "test": len(test_scores)},
        "targetCoverage": INTERVAL_LEVEL,
        "grades": GRADES,
        "metrics": {name: round(float(value), 4) if value is not None else None for name, value in metrics.items()},
    }
    return model, report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the student performance model.")
    parser.add_argument("--csv", type=Path, help="Private, de-identified CSV. Omit to generate fictional demo data.")
    args = parser.parse_args()
    try:
        inputs, scores = read_csv(args.csv) if args.csv else simulated_data(4800)
        model, report = train(inputs, scores, "custom" if args.csv else "synthetic")
        for path, artifact in ((MODEL_PATH, model), (REPORT_PATH, report)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
