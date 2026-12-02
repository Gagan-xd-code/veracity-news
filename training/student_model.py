import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "netlify/server/student-model.json"
REPORT_PATH = ROOT / "public/student-performance/model-report.json"
FEATURES = (
    {"key": "studyHours", "label": "Weekly study hours", "max": 40, "transform": "log1p"},
    {"key": "attendance", "label": "Attendance", "max": 100, "transform": "identity"},
    {"key": "previousMarks", "label": "Previous exam marks", "max": 100, "transform": "identity"},
    {"key": "assignmentScore", "label": "Assignment average", "max": 100, "transform": "identity"},
    {"key": "quizScore", "label": "Quiz average", "max": 100, "transform": "identity"},
    {"key": "practiceTests", "label": "Weekly practice tests", "max": 10, "transform": "log1p", "integer": True},
)
EXAMPLE = {"studyHours": 12, "attendance": 92, "previousMarks": 78,
           "assignmentScore": 86, "quizScore": 81, "practiceTests": 3}


def transform(value, feature):
    return math.log1p(value) if feature["transform"] == "log1p" else value


def valid_value(value, feature):
    return (type(value) in (float, int) and 0 <= value <= feature["max"]
            and (not feature.get("integer") or value % 1 == 0))


def rounded(value, digits):
    scale = 10 ** digits
    return math.floor(value * scale + 0.5) / scale


def predict(values, model):
    features = model["features"]
    if not isinstance(values, dict) or values.keys() - {feature["key"] for feature in features}:
        raise ValueError("Provide only the six academic input fields.")

    factors = []
    raw_score = model["referenceScore"]
    for feature in features:
        value = values.get(feature["key"])
        if not valid_value(value, feature):
            raise ValueError(f'{feature["label"]} must be between 0 and {feature["max"]}'
                             + (' and be a whole number.' if feature.get("integer") else '.'))
        effect = (transform(value, feature) - feature["reference"]) * feature["weight"]
        raw_score += effect
        factors.append({"key": feature["key"], "label": feature["label"], "effect": rounded(effect, 2)})

    estimate = max(0, min(100, raw_score))
    score = rounded(estimate, 1)
    radius = model["interval"]["radius"]
    return {
        "score": score,
        "grade": next(grade for cutoff, grade in model["grades"] if score >= cutoff),
        "range": {"low": rounded(max(0, estimate - radius), 1),
                  "high": rounded(min(100, estimate + radius), 1),
                  "level": model["interval"]["level"]},
        "referenceScore": rounded(model["referenceScore"], 1),
        "factors": sorted(factors, key=lambda factor: -abs(factor["effect"])),
        "modelVersion": model["version"],
        "dataKind": model["dataKind"],
    }


def main():
    parser = argparse.ArgumentParser(description="Predict a final mark with the exported student model.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", action="store_true", help="Use the dashboard's fictional example.")
    source.add_argument("--input", type=Path, help="JSON file with the six academic input fields.")
    args = parser.parse_args()
    try:
        model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        values = EXAMPLE if args.example else json.loads(args.input.read_text(encoding="utf-8"))
        print(json.dumps(predict(values, model), indent=2))
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
