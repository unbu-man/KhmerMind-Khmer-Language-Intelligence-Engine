import { DEFAULTS } from "./translation-model.mjs";
import { resetTrainingProcess, showTrainingProcess } from "./translation-training-process.mjs";

const get = id => document.getElementById(id);
const form = get("live-training-form");
const fields = form.querySelector("fieldset");
const chart = get("live-loss-chart");
const status = get("live-training-status");
const lossValues = get("live-loss-values");
const scores = get("live-final-scores");
const stop = get("stop-live-training");
const history = [];
let epochs = DEFAULTS.epochs;
let worker;

for (const [name, value] of Object.entries(DEFAULTS)) {
  form.elements.namedItem(name).defaultValue = value;
}

function drawChart() {
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  chart.width = Math.round(width * dpr);
  chart.height = Math.round(height * dpr);
  const ctx = chart.getContext("2d");
  if (!ctx) return;
  ctx.scale(dpr, dpr);
  const left = 34;
  const right = width - 12;
  const top = 12;
  const bottom = height - 30;
  const highest = history.length ? Math.max(...history.flatMap(row => [row.loss, row.heldOutLoss])) : 1;
  const upper = Math.max(1, Math.ceil(highest));
  const x = epoch => left + (epoch - 1) * (right - left) / Math.max(1, epochs - 1);
  const y = value => bottom - value * (bottom - top) / upper;
  const colors = getComputedStyle(chart);

  ctx.font = "12px system-ui";
  ctx.textBaseline = "middle";
  ctx.strokeStyle = colors.getPropertyValue("--rule").trim() || "#ccd7e4";
  ctx.fillStyle = "#41556b";
  for (let tick = 0; tick <= 4; tick++) {
    const value = tick * upper / 4;
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
    ctx.fillText(Number(value.toFixed(2)).toString(), 0, y(value));
  }
  ctx.fillText("1", left, bottom + 14);
  if (epochs > 1) {
    ctx.textAlign = "right";
    ctx.fillText(String(epochs), right, bottom + 14);
  }
  ctx.textAlign = "center";
  ctx.fillText("Epoch", (left + right) / 2, bottom + 14);

  for (const [key, color] of [["loss", "--navy"], ["heldOutLoss", "--teal"]]) {
    ctx.strokeStyle = ctx.fillStyle = colors.getPropertyValue(color).trim();
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (const row of history) ctx.lineTo(x(row.epoch), y(row[key]));
    ctx.stroke();
    const last = history.at(-1);
    if (last) {
      ctx.beginPath();
      ctx.arc(x(last.epoch), y(last[key]), 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function showPreview({ source, reference, target, text, ended }) {
  get("live-source").lang = target === "km" ? "en" : "km";
  get("live-source").textContent = source;
  get("live-reference").lang = target;
  get("live-reference").textContent = reference;
  const output = get("live-output");
  output.lang = target;
  output.textContent = text ? text + (ended ? "" : " …") : "Empty output";
}

form.addEventListener("submit", event => {
  event.preventDefault();
  const options = Object.fromEntries([...new FormData(form)].map(([key, value]) => [key, Number(value)]));
  history.length = 0;
  resetTrainingProcess("Capturing the first training batch…");
  epochs = options.epochs;
  for (const id of ["live-source", "live-output", "live-reference"]) get(id).textContent = "—";
  lossValues.textContent = "Cross-entropy per target token, in nats.";
  scores.textContent = "";
  status.textContent = "Training fresh weights…";
  fields.disabled = true;
  stop.disabled = false;
  drawChart();
  worker.postMessage({ type: "train", options, previewTarget: get("live-direction").value });
});

function launchWorker() {
  const instance = new Worker("./translation-full-worker.mjs", { type: "module" });
  worker = instance;
  instance.addEventListener("message", ({ data }) => {
    if (worker !== instance) return;
    if (data.type === "batch-trace") {
      showTrainingProcess(data.trace);
    } else if (data.type === "batch") {
      status.textContent = `Epoch ${data.epoch} of ${data.epochs} · examples ${data.processed.toLocaleString()}/${data.total.toLocaleString()}`;
    } else if (data.type === "progress") {
      history.push(data);
      drawChart();
      showPreview(data.preview);
      status.textContent = data.epoch === data.epochs
        ? "Training complete. Evaluating test translations…"
        : `Epoch ${data.epoch} of ${data.epochs} complete`;
      lossValues.textContent = `Training ${data.loss.toFixed(3)} · Validation ${data.heldOutLoss.toFixed(3)} nats per target token`;
    } else if (data.type === "ready") {
      status.textContent = `Ready to train on ${data.count.toLocaleString()} pairs`;
      fields.disabled = false;
    } else if (data.type === "finished") {
      const { km, en } = data.scores;
      scores.textContent = `Test exact matches · English → Khmer ${km.exact}/${km.total} · Khmer → English ${en.exact}/${en.total}`;
      status.textContent = `Finished ${epochs} ${epochs === 1 ? "epoch" : "epochs"}`;
      fields.disabled = false;
      stop.disabled = true;
    } else if (data.type === "error") {
      if (data.action === "train" && get("process-replay").disabled) {
        resetTrainingProcess("Training ended before the first batch was captured.");
      }
      status.textContent = data.message;
      stop.disabled = true;
      if (data.action === "train") fields.disabled = false;
    }
  });
  instance.addEventListener("error", () => {
    if (worker !== instance) return;
    stop.disabled = true;
    status.textContent = "The training worker stopped. Reload the page to try again.";
  });
  instance.postMessage({ type: "load" });
}

stop.addEventListener("click", () => {
  stop.disabled = true;
  status.textContent = "Run stopped. Reloading training data…";
  if (get("process-replay").disabled) resetTrainingProcess("Run stopped before the first batch was captured.");
  worker.terminate();
  launchWorker();
});

new ResizeObserver(drawChart).observe(chart);
launchWorker();
