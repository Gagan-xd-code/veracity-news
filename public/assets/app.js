const find = (id) => document.getElementById(id);
const form = find("analysis-form");
const text = find("news-text");
const submit = find("analyze-button");
const submitLabel = submit.querySelector("span");
const error = find("field-error");
const stage = find("result-stage");
const announcement = find("announcement");
const examples = find("examples");
const clear = find("clear");
const number = new Intl.NumberFormat("en-US");
const percent = new Intl.NumberFormat("en-US", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });

const formats = {
  headline: {
    label: "Headline text",
    placeholder: "e.g. City council approves funding for three new bus routes",
    max: 500,
    minimum: 3,
    reporting: "City council approves funding for three new bus routes",
    sensational: "SHOCKING: The miracle cure they don’t want you to know about!",
  },
  article: {
    label: "Article text",
    placeholder: "Paste the body of the article here, without the headline or a link.",
    max: 12000,
    minimum: 20,
    reporting: "The city council approved funding for three new bus routes at its Tuesday meeting. According to the city transportation department, the routes will connect residential neighborhoods with the central station. The department will publish a proposed schedule next month and hold two public hearings before service begins.",
    sensational: "SHOCKING discovery! They don't want you to know about this miracle cure. The shocking secret has been hidden for years, but now an anonymous insider has finally come forward. Share this with everyone you know before it disappears. The mainstream media will never tell you the truth!",
  },
};

let activeRequest;

function currentMode() {
  return form.elements.mode.value;
}

function updateCounter() {
  find("counter").textContent = `${number.format(text.value.length)} / ${number.format(text.maxLength)}`;
  clear.hidden = !text.value.length;
}

function updateFormat() {
  const mode = currentMode();
  const format = formats[mode];
  find("text-label").textContent = format.label;
  text.placeholder = format.placeholder;
  text.maxLength = format.max;
  text.dataset.mode = mode;
  find("field-hint").textContent = `Use at least ${format.minimum} English words.`;
  updateCounter();
}

function showError(message = "") {
  error.textContent = message;
  error.hidden = !message;
  text.setAttribute("aria-invalid", String(Boolean(message)));
  text.setAttribute("aria-describedby", message ? "field-hint field-error" : "field-hint");
}

function setStage(state) {
  stage.dataset.state = state;
  stage.setAttribute("aria-busy", String(state === "loading"));
  find("empty-state").hidden = state !== "empty";
  find("loading-state").hidden = state !== "loading";
  find("verdict-state").hidden = state !== "real" && state !== "fake";
  submit.disabled = state === "loading";
  submitLabel.textContent = state === "loading" ? "Analyzing text…" : "Analyze text";
}

function invalidateResult() {
  activeRequest?.abort();
  activeRequest = undefined;
  showError();
  setStage("empty");
  announcement.textContent = "";
}

function renderResult(result) {
  const isFake = result.verdict === "FAKE";
  const confidence = Math.min(result.confidence, 0.999);
  const confidenceLabel = percent.format(confidence);
  find("verdict-label").textContent = result.verdict;
  find("verdict-symbol").setAttribute("href", isFake ? "#i-flag" : "#i-check");
  find("verdict-description").textContent = isFake
    ? "The text is closer to examples labeled fake in the training data."
    : "The text is closer to examples labeled real in the training data.";
  find("confidence-value").textContent = confidenceLabel;
  find("confidence-meter").value = confidence * 100;
  find("coverage-note").hidden = !(result.coverage < 0.55);

  const items = result.signals.map((term) => {
    const item = document.createElement("li");
    item.textContent = term;
    return item;
  });
  find("signal-list").replaceChildren(...items);
  find("signals").hidden = !items.length;
  setStage(isFake ? "fake" : "real");
  announcement.textContent = `${result.verdict}. Model confidence ${confidenceLabel}. This is a model prediction, not a verified fact-check.`;
  if (stage.getBoundingClientRect().top >= window.innerHeight) stage.scrollIntoView({ block: "nearest" });
}

form.addEventListener("change", (event) => {
  if (event.target.name !== "mode") return;
  invalidateResult();
  updateFormat();
});

text.addEventListener("input", () => {
  invalidateResult();
  updateCounter();
});

clear.addEventListener("click", () => {
  text.value = "";
  invalidateResult();
  updateCounter();
  text.focus();
});

examples.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-example]");
  if (!button) return;
  text.value = formats[currentMode()][button.dataset.example];
  invalidateResult();
  updateCounter();
  examples.open = false;
  text.focus();
});

document.addEventListener("click", (event) => {
  if (!examples.contains(event.target)) examples.open = false;
});

examples.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !examples.open) return;
  examples.open = false;
  examples.querySelector("summary").focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (activeRequest) return;
  const mode = currentMode();
  const value = text.value;
  const format = formats[mode];
  showError();

  if (!value.trim() || value.length > format.max) {
    showError(!value.trim() ? "Enter a headline or article to get started." : `Use no more than ${number.format(format.max)} characters in this format.`);
    text.focus();
    return;
  }

  const controller = new AbortController();
  activeRequest = controller;
  const timeout = window.setTimeout(() => controller.abort(), 24000);
  setStage("loading");
  announcement.textContent = "Analyzing your text.";

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, text: value }),
      signal: controller.signal,
    });
    const data = await response.json();
    if (activeRequest !== controller) return;
    if (response.ok) {
      renderResult(data);
    } else {
      setStage("empty");
      announcement.textContent = "";
      showError(data.error ?? "Analysis is temporarily unavailable. Try again in a moment.");
    }
  } catch {
    if (activeRequest !== controller) return;
    setStage("empty");
    announcement.textContent = "";
    showError("Analysis is temporarily unavailable. Try again in a moment.");
  } finally {
    window.clearTimeout(timeout);
    if (activeRequest === controller) activeRequest = undefined;
  }
});

async function loadEvaluation() {
  try {
    const response = await fetch("/assets/model-report.json");
    if (!response.ok) return;
    const { evaluation } = await response.json();
    for (const mode of Object.keys(formats)) {
      find(`${mode}-accuracy`).textContent = percent.format(evaluation[mode].accuracy);
      find(`${mode}-count`).textContent = `${number.format(evaluation[mode].scoredRows)} scored examples`;
    }
    find("metrics").hidden = false;
  } catch {
    find("metrics").hidden = true;
  }
}

updateFormat();
loadEvaluation();
