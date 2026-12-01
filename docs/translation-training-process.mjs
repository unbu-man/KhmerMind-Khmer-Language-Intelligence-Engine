const get = id => document.getElementById(id);
const steps = [...get("process-steps").querySelectorAll("button")];
const replay = get("process-replay");
const explanation = get("process-explanation");
const value = get("process-value");
const sample = get("process-sample");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let details = [];
let timer;

const tokenLabel = text => text.trim() || "(space)";
const percent = number => (number * 100).toFixed(2) + "%";

function showStep(index) {
  steps.forEach((button, i) => {
    if (i === index) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  [explanation.textContent, value.textContent] = details[index];
}

function play() {
  clearTimeout(timer);
  showStep(0);
  if (reducedMotion.matches) return;
  let index = 0;
  function next() {
    showStep(++index);
    if (index < steps.length - 1) timer = setTimeout(next, 1200);
  }
  timer = setTimeout(next, 1200);
}

for (const [index, button] of steps.entries()) {
  button.addEventListener("click", () => {
    clearTimeout(timer);
    showStep(index);
  });
}
replay.addEventListener("click", play);

export function resetTrainingProcess(message) {
  clearTimeout(timer);
  details = [];
  for (const button of steps) {
    button.disabled = true;
    button.removeAttribute("aria-current");
  }
  replay.disabled = true;
  sample.hidden = true;
  explanation.textContent = message;
  value.textContent = "";
}

export function showTrainingProcess(trace) {
  const source = get("process-source");
  const reference = get("process-reference");
  source.lang = trace.target === "km" ? "en" : "km";
  source.textContent = trace.source;
  reference.lang = trace.target;
  reference.textContent = trace.reference;
  sample.hidden = false;

  details = [
    [
      "The tokenizer splits the source into pieces. Start, target language and separator tokens tell the model how to read the sequence.",
      `Source tokens (${trace.sourceTokens.length}) · ${trace.sourceTokens.map(tokenLabel).join(" | ")}`,
    ],
    [
      "Each token gets a learned vector. The model adds a second vector for its position.",
      `${trace.prefixLength} positions in the prefix × ${trace.width} values per position`,
    ],
    [
      "Each attention head mixes information from visible tokens. When scoring the first target token, the separator position can see the full source.",
      trace.attention.map(({ piece, weight }, i) => `Head ${i + 1} · highest weight on “${tokenLabel(piece)}” (${percent(weight)})`).join(" · "),
    ],
    [
      "The feed-forward network applies ReLU between two learned projections. A residual connection adds back the input to this stage.",
      `Feature width · ${trace.width} → ${trace.hidden} → ${trace.width}`,
    ],
    [
      "The output layer scores each vocabulary token. Cross-entropy uses the probabilities of the correct target tokens.",
      `First target “${tokenLabel(trace.targetPiece)}” · ${percent(trace.targetProbability)} probability among ${trace.vocabSize} choices · batch loss ${(trace.totalLoss / trace.targets).toFixed(3)} nats per target token`,
    ],
    [
      "Backpropagation computes the gradients of the target loss. The batch combines gradients from all of its examples.",
      `${trace.batchSize} examples · ${trace.targets} target tokens · gradient norm ${trace.gradientNorm.toFixed(3)} before clipping`,
    ],
    [
      "Adam uses the batch gradients and the chosen learning rate to update the weights.",
      `${trace.changed.toLocaleString()} of ${trace.parameters.toLocaleString()} weights changed in this update · learning rate ${trace.rate}`,
    ],
  ];
  for (const button of steps) button.disabled = false;
  replay.disabled = false;
  play();
}
