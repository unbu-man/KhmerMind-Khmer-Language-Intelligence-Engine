const element = id => document.getElementById(id);
const status = element("status");
const promptField = element("prompt");
const canvas = element("loss-chart");
const history = [];
const trainingFields = ["context", "epochs", "rate", "layers", "width", "heads", "hidden", "batch", "seed"];
let targetEpochs = element("epochs").valueAsNumber;
let counts;
let modelInfo;
let ready = false;
let busy = false;
let worker;

function setStatus(text, error = false) {
  status.textContent = text;
  status.toggleAttribute("data-error", error);
}

function setControls() {
  element("start").disabled = !ready || busy;
  element("stop").disabled = !busy;
  element("sample").disabled = !ready || busy;
  for (const id of trainingFields) element(id).disabled = busy;
}

function validateHeads() {
  const width = element("width").valueAsNumber;
  const heads = element("heads");
  const count = heads.valueAsNumber;
  const incompatible = Number.isInteger(width) && Number.isInteger(count) && count > 0
    && width % count !== 0;
  const message = incompatible ? "Embedding width must be divisible by the number of attention heads." : "";
  heads.setCustomValidity(message);
  if (incompatible) heads.setAttribute("aria-invalid", "true");
  else heads.removeAttribute("aria-invalid");
  element("architecture-error").textContent = message;
}

function showModelInfo() {
  if (!counts || !modelInfo) return;
  element("model-info").textContent =
    `${counts.training} train / ${counts.validation} validation sentences · ${counts.characters} symbols · ${modelInfo.parameters.toLocaleString()} parameters · ${modelInfo.layers} layer(s), ${modelInfo.heads} head(s)`;
}

function plot() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  const left = 32;
  const top = 13;
  const right = width - 15;
  const bottom = height - 29;
  const maximum = Math.max(4, ...history.map(row => Math.ceil(Math.max(row.train, row.validation))));
  const x = epoch => left + (right - left) * (epoch / targetEpochs);
  const y = loss => bottom - (bottom - top) * (loss / maximum);
  context.font = "12px system-ui";
  context.fillStyle = "#4e6274";
  context.strokeStyle = "#dbe3eb";
  for (let i = 0; i <= 4; i++) {
    const value = maximum * i / 4;
    const line = y(value);
    context.beginPath();
    context.moveTo(left, line);
    context.lineTo(right, line);
    context.stroke();
    context.textAlign = "right";
    context.fillText(Number(value.toFixed(2)), left - 6, line + 4);
  }
  context.textAlign = "center";
  for (const epoch of new Set([0, Math.floor(targetEpochs / 2), targetEpochs])) {
    context.fillText(epoch, x(epoch), bottom + 18);
  }
  if (!history.length) return;
  for (const [key, color] of [["train", "#204d79"], ["validation", "#00746a"]]) {
    context.strokeStyle = color;
    context.fillStyle = color;
    context.lineWidth = 2;
    context.beginPath();
    history.forEach((row, index) => {
      if (index === 0) context.moveTo(x(row.epoch), y(row[key]));
      else context.lineTo(x(row.epoch), y(row[key]));
    });
    context.stroke();
    const last = history.at(-1);
    context.beginPath();
    context.arc(x(last.epoch), y(last[key]), 3, 0, Math.PI * 2);
    context.fill();
  }
}

function showMetrics() {
  const current = history.at(-1);
  element("train-loss").textContent = current?.train.toFixed(3) ?? "—";
  element("val-loss").textContent = current?.validation.toFixed(3) ?? "—";
  element("epoch").textContent = current ? `${current.epoch} / ${targetEpochs}` : "—";
  canvas.setAttribute("aria-label", current
    ? `Epoch ${current.epoch}. Training loss ${current.train.toFixed(3)}. Validation loss ${current.validation.toFixed(3)}.`
    : "Training and validation loss by epoch");
  plot();
}

function charLabel(char) {
  if (char === "⟨start⟩") return "Start";
  if (char === "⟨end⟩") return "End";
  if (char === "�") return "Unknown";
  return /^\p{M}$/u.test(char) ? "◌" + char : char;
}

function showPrediction(data) {
  element("prefix").textContent = promptField.value;
  element("continuation").textContent = data.continuation || " (end of sequence)";
  const bars = document.createDocumentFragment();
  const scale = Math.max(.10, data.next[0]?.probability ?? 0);
  for (const { char, probability } of data.next) {
    const row = document.createElement("div");
    row.className = "character-bar";
    row.setAttribute("role", "listitem");
    const amount = document.createElement("div");
    amount.className = "amount";
    amount.textContent = `${(probability * 100).toFixed(1)}%`;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.height = `${100 * probability / scale}%`;
    track.append(fill);
    const label = document.createElement("div");
    label.className = "character-name";
    label.textContent = charLabel(char);
    row.append(amount, track, label);
    bars.append(row);
  }
  element("character-chart").replaceChildren(bars);
}

function sendPrompt() {
  if (!worker) return;
  const temperature = element("temperature");
  const length = element("length");
  if (!temperature.checkValidity() || !length.checkValidity() || !temperature.value || !length.value) return;
  worker.postMessage({
    type: "prompt", prompt: promptField.value, temperature: Number(temperature.value), length: Number(length.value),
  });
}

function load() {
  worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
  worker.addEventListener("error", () => {
    setStatus("Could not start the training worker.", true);
    ready = false;
    busy = false;
    setControls();
  });
  worker.addEventListener("message", ({ data }) => {
    if (data.type === "model") {
      modelInfo = data;
      showModelInfo();
    } else if (data.type === "ready") {
      counts = data;
      ready = true;
      setStatus("Ready · fresh model");
      setControls();
      showModelInfo();
    } else if (data.type === "epoch") {
      history.push(data);
      showMetrics();
    } else if (data.type === "prediction") {
      showPrediction(data);
    } else if (data.type === "sample") {
      element("context").value = data.context;
      element("rate").value = data.rate;
      const defaults = { layers: 1, width: 16, heads: 2, hidden: 24, batch: 1, seed: 19 };
      for (const [id, value] of Object.entries(defaults)) element(id).value = value;
      validateHeads();
      targetEpochs = data.history.at(-1).epoch;
      element("epochs").value = targetEpochs;
      history.splice(0, history.length, ...data.history);
      showMetrics();
    } else if (data.type === "status" || data.type === "error") {
      busy = false;
      setStatus(data.text, data.type === "error");
      setControls();
    }
  });
  worker.postMessage({ type: "init" });
}

element("controls").addEventListener("submit", event => {
  event.preventDefault();
  if (!ready || busy) return;
  validateHeads();
  if (!event.currentTarget.reportValidity()) return;
  targetEpochs = Number(element("epochs").value);
  history.length = 0;
  busy = true;
  setStatus("Training…");
  setControls();
  showMetrics();
  worker.postMessage({
    type: "start", epochs: targetEpochs, context: Number(element("context").value),
    rate: Number(element("rate").value), batch: Number(element("batch").value),
    seed: Number(element("seed").value),
    architecture: Object.fromEntries(["layers", "width", "heads", "hidden"].map(
      name => [name, Number(element(name).value)]
    )),
  });
});
for (const field of ["width", "heads"]) element(field).addEventListener("input", validateHeads);
element("stop").addEventListener("click", () => worker.postMessage({ type: "stop" }));
element("sample").addEventListener("click", () => {
  busy = true;
  setStatus("Loading trained sample…");
  setControls();
  worker.postMessage({ type: "sample" });
});
promptField.addEventListener("input", sendPrompt);
element("temperature").addEventListener("change", sendPrompt);
element("length").addEventListener("change", sendPrompt);
document.querySelectorAll("[data-prompt]").forEach(button => {
  button.addEventListener("click", () => {
    promptField.value = button.dataset.prompt;
    sendPrompt();
  });
});
new ResizeObserver(plot).observe(canvas);
load();
