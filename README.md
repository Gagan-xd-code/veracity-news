# Machine Learning Demos

This project hosts **Gradepath**, the student performance predictor at `/student-performance/`, alongside **Verity**, the news classifier at `/`.

## Gradepath — Student Performance Predictor

Gradepath estimates a final exam score out of 100 from weekly study hours, attendance percentage, previous exam marks, assignment and quiz averages, and a weekly practice test count. It shows an illustrative letter grade, an estimated range, and contributions relative to the model’s training reference. Contributions describe the fitted model, not causal effects or recommendations.

Start the site with `npm ci` and `netlify dev --port 8889` using Node.js 24. Open `http://localhost:8889/student-performance/` to try the example or enter another scenario. No accounts, external model APIs, storage, or Python runtime are required for the deployed dashboard. The app does not store or log submitted academic inputs.

### Predict with the API

```sh
curl http://localhost:8889/api/student/predict \
  -H 'Content-Type: application/json' \
  --data '{"studyHours":12,"attendance":92,"previousMarks":78,"assignmentScore":86,"quizScore":81,"practiceTests":3}'
```

Send all six fields as numbers. Weekly study hours must be 0–40, practice tests a whole number from 0–10, and the remaining fields 0–100. The response includes `score`, `grade`, `range` (`low`, `high`, and target `level`), `referenceScore`, ordered `factors` in score points, `modelVersion`, and `dataKind`. Invalid values return HTTP 422 with a field-specific message. Grades use thresholds A ≥ 90, B ≥ 80, C ≥ 70, D ≥ 60, and F below 60, after rounding the score to one decimal place.

### Train and predict with Python

Use Python 3.12 or 3.13 to train with scikit-learn. In an activated virtual environment, run:

```sh
python -m pip install -r training/requirements.txt
python training/train_student.py
python training/student_model.py --example
```

Use `python training/student_model.py --input scenario.json` for standalone Python inference with the same JSON object as the API. Training exports `netlify/server/student-model.json` and `public/student-performance/model-report.json`; update both together when retraining. The Netlify endpoint reads the exported coefficients and applies the same transforms and bounds as the Python predictor.

The default model uses 4,800 **synthetic** records from a seeded simulator. It fits standardized ridge regression on 60% of the records, calibrates the empirical 90% score range on a separate 20%, and evaluates against the remaining 20% and a training-mean baseline. The shipped model has a 4.37-point mean absolute error (vs. 8.70 for the baseline), 5.47-point RMSE, and 90.9% observed range coverage on the simulated holdout. Those results do not establish accuracy on real students or guarantee that an individual score falls in the displayed range. Do not use the demo for grading, placement, or eligibility.

To train on your own data, run `python training/train_student.py --csv /path/to/student-records.csv`. The CSV must have at least 200 complete, de-identified rows with one row per student and exactly these headers: `studyHours,attendance,previousMarks,assignmentScore,quizScore,practiceTests,finalScore`. The target `finalScore` is the eventual exam score out of 100; all inputs must be known before that exam. Keep source data outside the repository. Before relying on a custom model, validate it on an independent cohort from the intended setting and assess performance across relevant groups.

## Verity — Fake News Detector

Verity predicts whether English news text resembles examples labeled **REAL** or **FAKE**. It provides a model-confidence score and highlights the terms that most supported the prediction. It does not check facts, inspect publishers, or search for corroborating sources. Submitted text is processed for the request and is not stored by the application.

## Run Locally

Use Node.js 24 and Netlify CLI 27.17 or newer. From the project root:

```sh
npm ci
netlify dev --port 8889
```

Open `http://localhost:8889`, choose **Headline** or **Full article**, and paste text or load an example. The frontend uses HTML, CSS, and browser JavaScript. The Netlify Server hosts inference in Node.js; it does not require Python, a database, or an external model API to run.

## API

Send English text with `POST /api/analyze`. Headline mode accepts up to 500 characters and requires at least 3 word tokens. Article mode accepts up to 12,000 characters and requires at least 20. A successful response includes `verdict` (`REAL` or `FAKE`), `confidence` (0–1), `coverage` (fraction of tokens in the model’s vocabulary), `signals`, and `mode`. The endpoint rejects invalid input or text without a recognized feature.

```sh
curl http://localhost:8889/api/analyze \
  -H 'Content-Type: application/json' \
  --data '{"mode":"headline","text":"City council approves funding for three new bus routes"}'
```

## Training and Evaluation

The two classifiers use word and word-pair TF-IDF features and logistic regression. The training pipeline removes selected wire-service markers and URLs, deduplicates normalized headlines and article openings before splitting, and uses an 80/10/10 stratified split for fitting, probability calibration, and evaluation. It exports compressed model weights and a machine-readable report. The published report includes accuracy, balanced accuracy, macro F1, and coverage counts.

| Mode | Accuracy | Macro F1 | Scored / holdout |
| --- | ---: | ---: | ---: |
| Headline | 90.57% | 90.43% | 6,128 / 6,129 |
| Full article | 96.38% | 96.32% | 6,076 / 6,076 |

Training data: *WELFake dataset for fake news detection in text data* by Pawan Kumar Verma, Prateek Agrawal, and Radu Prodan, Zenodo DOI `10.5281/zenodo.4561253` (CC BY 4.0). The training script interprets the downloaded CSV as `0 = real, 1 = fake`: its class counts match the dataset's published class totals with this mapping, and all 21,138 rows with a recognized Reuters dateline are labeled `0`. The prose label legend in the Zenodo description has this order reversed.

To regenerate `netlify/server/model.json.gz` and `public/assets/model-report.json`, use Python 3.10 or newer and the original CSV with MD5 `73c9675a4b3d09f86a6933d0b8d7d908`:

```sh
curl -fL 'https://zenodo.org/records/4561253/files/WELFake_Dataset.csv?download=1' -o WELFake_Dataset.csv
python3 -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt
python training/train.py WELFake_Dataset.csv
```

These are results on held-out rows from the same dataset, not on current reporting or an independent source split. Related stories, publisher cues, labeling errors, topical bias, and publication-era patterns can inflate the scores or produce confident mistakes. Confidence describes which training label the model favors, not how likely the claims are to be true.
