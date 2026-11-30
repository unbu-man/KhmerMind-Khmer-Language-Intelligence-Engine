import { DEFAULTS } from "./translation-model.mjs";

const worker = new Worker("./translation-worker.mjs", { type: "module" });
const get = id => document.getElementById(id);
const status = get("status");
const direction = get("direction");
const source = get("source");
const output = get("output");
const reference = get("reference");
const outputDetails = get("output-details");
const train = get("train");
for (const [name, value] of Object.entries(DEFAULTS)) train.elements.namedItem(name).value = value;
let predictions = [];
let exampleIndex = 0;

function busy(value) {
  train.querySelector("fieldset").disabled = value;
  get("predict").disabled = value;
  get("example").disabled = value;
  get("training-example").disabled = value;
  direction.disabled = value;
  source.readOnly = value;
}

function resetOutput() {
  get("reference-panel").hidden = true;
  output.textContent = "—";
  outputDetails.textContent = "";
}

function showOutput(row) {
  output.lang = direction.value;
  output.textContent = row.text || "The model returned an empty translation.";
  outputDetails.textContent = [
    row.unknown ? `${row.unknown} source characters outside the training vocabulary.` : "",
    row.ended ? "" : "The model reached its output limit.",
  ].filter(Boolean).join(" ");
}

function setDirection() {
  source.lang = direction.value === "en" ? "km" : "en";
  resetOutput();
}

direction.addEventListener("change", () => {
  source.value = "";
  exampleIndex = 0;
  setDirection();
});
source.addEventListener("input", resetOutput);
get("example").addEventListener("click", () => {
  const rows = predictions.filter(row => row.target === direction.value);
  const row = rows[exampleIndex++ % rows.length];
  showExample(row, "Held-out reference");
});

function showExample(row, label) {
  source.value = row.source;
  reference.lang = direction.value;
  get("reference-title").textContent = label;
  reference.textContent = row.reference;
  get("reference-panel").hidden = false;
  showOutput(row);
}

get("training-example").addEventListener("click", () => {
  status.textContent = "Translating a training sentence…";
  busy(true);
  worker.postMessage({ type: "training-example", target: direction.value });
});

get("translate").addEventListener("submit", event => {
  event.preventDefault();
  status.textContent = "Translating…";
  busy(true);
  worker.postMessage({ type: "translate", target: direction.value, source: source.value });
});
train.addEventListener("submit", event => {
  event.preventDefault();
  const options = Object.fromEntries([...new FormData(train)].map(([key, value]) => [key, Number(value)]));
  busy(true);
  resetOutput();
  get("scores").textContent = "Evaluation pending.";
  get("character-error").textContent = "";
  status.textContent = "Training fresh weights…";
  worker.postMessage({ type: "train", options });
});

worker.addEventListener("message", ({ data }) => {
  if (data.type === "progress") {
    status.textContent = `Epoch ${data.epoch} of ${data.epochs} · training loss ${data.loss.toFixed(3)}`;
  } else if (data.type === "ready") {
    predictions = data.predictions;
    exampleIndex = 0;
    const { en, km } = data.scores;
    get("scores").textContent = `Exact matches · Khmer → English ${en.exact}/${en.total} · English → Khmer ${km.exact}/${km.total}`;
    const percent = value => Number.isFinite(value) ? Math.round(100 * value) + "%" : "—";
    get("character-error").textContent = `Mean character error · Khmer → English ${percent(en.meanCharacterError)} · English → Khmer ${percent(km.meanCharacterError)}`;
    status.textContent = "Model ready";
    busy(false);
    get(data.savedModel ? "training-example" : "example").click();
  } else if (data.type === "training-example") {
    showExample(data, "Training reference · seen during training");
    status.textContent = "Model ready";
    busy(false);
  } else if (data.type === "result") {
    showOutput(data);
    status.textContent = "Model ready";
    busy(false);
  } else if (data.type === "error") {
    status.textContent = data.message;
    if (data.action === "translate" || data.action === "training-example") busy(false);
    if (data.action === "train") worker.postMessage({ type: "load" });
  }
});

worker.addEventListener("error", () => {
  status.textContent = "The translation worker could not start. Reload the page to retry.";
});
busy(true);
setDirection();
worker.postMessage({ type: "load" });
