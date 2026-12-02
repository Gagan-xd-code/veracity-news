import argparse
import csv
import gzip
import io
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
SEED = 17
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
DATELINE = re.compile(r"^\s*[^\n]{0,95}?\((?:reuters|ap|afp|bloomberg)\)\s*[-–—:]\s*", re.IGNORECASE)
PUBLISHER = re.compile(r"\b(?:reuters|associated press|agence france presse|bloomberg)\b", re.IGNORECASE)
WORDS = re.compile(r"[a-z]{2,}")
MODES = {"headline": (500, 3, 18000), "article": (12000, 20, 26000)}


def tokens(text, limit):
    clipped = text.strip().encode("utf-16-le")[:limit * 2].decode("utf-16-le", "ignore")
    return WORDS.findall(PUBLISHER.sub(" ", URL.sub(" ", DATELINE.sub("", clipped))).lower())


def dataset(path):
    unique = {}
    conflicts = set()
    csv.field_size_limit(16 * 1024 * 1024)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["label"] not in ("0", "1"):
                continue
            title = " ".join(tokens(row["title"] or "", MODES["headline"][0]))
            body = " ".join(tokens(row["text"] or "", MODES["article"][0]))
            if not title and not body:
                continue
            label = int(row["label"])
            key = title or body
            if key in unique and unique[key][2] != label:
                conflicts.add(key)
            if key not in unique or len(body) > len(unique[key][1]):
                unique[key] = (title, body, label)

    bodies = set()
    rows = []
    for key, record in unique.items():
        if key in conflicts:
            continue
        title, body, label = record
        if body:
            body_key = " ".join(body.split()[:100])
            if body_key in bodies:
                continue
            bodies.add(body_key)
        rows.append((title, body, label))
    return rows


def model_for(train, calibration, test, mode):
    _, minimum, vocabulary = MODES[mode]
    position = 0 if mode == "headline" else 1

    def select(rows):
        filtered = [(row[position], row[2]) for row in rows if len(row[position].split()) >= minimum]
        return list(zip(*filtered))

    train_text, train_labels = select(train)
    cal_text, cal_labels = select(calibration)
    test_text, test_labels = select(test)

    vectorizer = TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False,
        ngram_range=(1, 2), min_df=3, max_df=0.96,
        max_features=vocabulary, sublinear_tf=True,
    )
    model = LogisticRegression(C=4, solver="liblinear", random_state=SEED)
    model.fit(vectorizer.fit_transform(train_text), train_labels)
    calibrator = LogisticRegression(C=100, solver="lbfgs", random_state=SEED)
    calibration_scores = model.decision_function(vectorizer.transform(cal_text)).reshape(-1, 1)
    calibrator.fit(calibration_scores, cal_labels)
    test_vectors = vectorizer.transform(test_text)
    covered = test_vectors.getnnz(axis=1) > 0
    probabilities = calibrator.predict_proba(model.decision_function(test_vectors[covered]).reshape(-1, 1))[:, 1]
    actual = [label for label, matched in zip(test_labels, covered) if matched]
    prediction = probabilities >= 0.5
    weights = {
        term: [round(float(vectorizer.idf_[index]), 7), round(float(model.coef_[0][index]), 7)]
        for term, index in vectorizer.vocabulary_.items()
    }
    metrics = {
        "trainingRows": len(train_text), "calibrationRows": len(cal_text),
        "testRows": len(test_text), "scoredRows": len(actual),
        "accuracy": round(float(accuracy_score(actual, prediction)), 4),
        "balancedAccuracy": round(float(balanced_accuracy_score(actual, prediction)), 4),
        "macroF1": round(float(f1_score(actual, prediction, average="macro")), 4),
        "features": len(weights),
    }
    return {
        "intercept": float(model.intercept_[0]),
        "scale": float(calibrator.coef_[0][0]),
        "offset": float(calibrator.intercept_[0]),
        "terms": dict(sorted(weights.items())),
    }, metrics


def main():
    parser = argparse.ArgumentParser(description="Train and export the two Verity classifiers.")
    parser.add_argument("csv", type=Path, help="Path to the original Zenodo WELFake CSV")
    args = parser.parse_args()

    rows = dataset(args.csv)
    train, remainder = train_test_split(rows, test_size=0.2, random_state=SEED, stratify=[row[2] for row in rows])
    calibration, test = train_test_split(remainder, test_size=0.5, random_state=SEED, stratify=[row[2] for row in remainder])
    models = {}
    evaluation = {}
    for mode in MODES:
        models[mode], evaluation[mode] = model_for(train, calibration, test, mode)
        print(mode, evaluation[mode], flush=True)

    with (ROOT / "netlify/server/model.json.gz").open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8") as destination:
                json.dump(models, destination, separators=(",", ":"))
    report = {"dataset": "WELFake", "doi": "10.5281/zenodo.4561253", "model": "TF-IDF + logistic regression", "evaluation": evaluation}
    (ROOT / "public/assets/model-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
