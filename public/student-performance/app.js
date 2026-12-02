const get = (id) => document.getElementById(id);
const form = get("prediction-form");
const fields = [...form.querySelectorAll("input")];
const predictButton = get("predict-button");
const errorMessage = get("form-error");
const announcement = get("announcement");
const resultContent = get("result-content");
const resultLoading = get("loading-result");
const emptyResult = get("empty-result");
const scoreFormat = new Intl.NumberFormat("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const percentFormat = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const numberFormat = new Intl.NumberFormat("en");
let pendingRequest;

function showResultState(state, title, description) {
  resultContent.hidden = state !== "complete";
  resultLoading.hidden = state !== "loading";
  emptyResult.hidden = state !== "empty";
  get("prediction").setAttribute("aria-busy", String(state === "loading"));
  predictButton.disabled = state === "loading";
  if (state === "empty") {
    get("empty-title").textContent = title;
    get("empty-description").textContent = description;
  }
}

function clearError() {
  errorMessage.hidden = true;
  fields.forEach((field) => field.removeAttribute("aria-invalid"));
}

function showError(message, fieldName) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
  const field = fields.find((input) => input.name === fieldName);
  if (field) {
    field.setAttribute("aria-invalid", "true");
    field.focus();
  }
}

function abandonPrediction() {
  pendingRequest?.abort();
  pendingRequest = undefined;
  clearError();
  announcement.textContent = "";
}

function renderFactors(factors, maxEffect) {
  return factors.map(({ label, effect }) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    const track = document.createElement("span");
    const fill = document.createElement("span");
    const points = document.createElement("strong");
    name.textContent = label;
    track.className = "factor-track";
    track.setAttribute("aria-hidden", "true");
    fill.style.setProperty("--fill", `${(Math.abs(effect) / maxEffect) * 100}%`);
    if (effect < 0) row.className = "negative";
    track.append(fill);
    points.textContent = `${effect > 0 ? "+" : effect < 0 ? "−" : ""}${Math.abs(effect).toFixed(2)}`;
    row.append(name, track, points);
    return row;
  });
}

function renderPrediction(result) {
  const { score, grade, range, referenceScore, factors, dataKind } = result;
  const interval = `${scoreFormat.format(range.low)}–${scoreFormat.format(range.high)}`;
  get("score-value").textContent = scoreFormat.format(score);
  get("grade-value").textContent = grade;
  get("range-value").textContent = interval;
  get("range-caption").textContent = `${percentFormat.format(range.level)} target coverage on ${dataKind === "synthetic" ? "demo" : "evaluation"} data`;
  get("reference-value").textContent = `${scoreFormat.format(referenceScore)} pts`;
  get("result-note-text").textContent = dataKind === "synthetic"
    ? "Trained on simulated records. Use this estimate to explore scenarios, not to assess students."
    : "This estimate reflects the supplied training data and should not be used to make decisions about a student.";
  get("dial-progress").setAttribute("stroke-dasharray", `${score} 100`);
  const maxEffect = Math.max(1, ...factors.map(({ effect }) => Math.abs(effect)));
  get("top-factors").replaceChildren(...renderFactors(factors.slice(0, 3), maxEffect));
  get("other-factors").replaceChildren(...renderFactors(factors.slice(3), maxEffect));
  showResultState("complete");
  announcement.textContent = `Estimated score ${scoreFormat.format(score)} out of 100, illustrative grade ${grade}. Estimated range ${interval}.`;
}

async function runPrediction({ reveal = false } = {}) {
  abandonPrediction();
  const controller = new AbortController();
  pendingRequest = controller;
  showResultState("loading");
  announcement.textContent = "Estimating your score.";

  try {
    const response = await fetch("/api/student/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(fields.map((field) => [field.name, field.valueAsNumber]))),
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(24000)]),
    });
    if (controller.signal.aborted) return;
    if (response.status === 422) {
      const { error, field } = await response.json();
      if (controller.signal.aborted) return;
      showResultState("empty", "Check your inputs", "Correct the highlighted value and try again.");
      announcement.textContent = "";
      showError(error, field);
      return;
    }
    if (!response.ok) throw new Error("Prediction request failed.");
    const result = await response.json();
    if (!controller.signal.aborted) {
      renderPrediction(result);
      if (reveal && matchMedia("(max-width: 680px)").matches) {
        get("result-title").focus({ preventScroll: true });
        get("prediction").scrollIntoView({ block: "start" });
      }
    }
  } catch {
    if (controller.signal.aborted) return;
    showResultState("empty", "Estimate unavailable", "Your inputs are still here. Try predicting again.");
    announcement.textContent = "";
    showError("The prediction service couldn’t respond. Please try again.");
  } finally {
    if (pendingRequest === controller) pendingRequest = undefined;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  runPrediction({ reveal: true });
});

form.addEventListener("input", () => {
  abandonPrediction();
  get("scenario-label").textContent = "Custom scenario";
  showResultState("empty", "Ready for a new estimate", "Select Predict score to calculate an outlook with these inputs.");
});

get("load-example").addEventListener("click", () => {
  form.reset();
  get("scenario-label").textContent = "Example scenario";
  runPrediction();
});

get("clear-button").addEventListener("click", () => {
  abandonPrediction();
  fields.forEach((field) => { field.value = ""; });
  get("scenario-label").textContent = "Custom scenario";
  showResultState("empty", "Your estimate goes here", "Fill in the academic inputs or load the example to get started.");
  fields[0].focus();
});

async function loadReport() {
  try {
    const response = await fetch(new URL("./model-report.json", import.meta.url));
    if (!response.ok) throw new Error("Evaluation report unavailable.");
    const { algorithm, dataKind, rows, split, metrics } = await response.json();
    const synthetic = dataKind === "synthetic";
    get("metrics-caption").textContent = `${algorithm} · ${numberFormat.format(split.test)} held-out ${synthetic ? "simulated" : "evaluation"} records of ${numberFormat.format(rows)} total`;
    get("metric-mae").textContent = `${scoreFormat.format(metrics.mae)} pts`;
    get("metric-baseline").textContent = `${scoreFormat.format(metrics.baselineMae)} pts`;
    get("metric-coverage").textContent = percentFormat.format(metrics.coverage);
    if (!synthetic) {
      get("model-badge-label").textContent = "CUSTOM MODEL";
      get("model-source").textContent = "Gradepath uses a ridge regression model trained in Python on a supplied dataset. Held-out metrics describe that dataset only and do not establish validity elsewhere. The example inputs are fictional.";
    }
  } catch {
    get("metrics-caption").textContent = "Model evaluation is temporarily unavailable.";
  }
}

runPrediction();
loadReport();
