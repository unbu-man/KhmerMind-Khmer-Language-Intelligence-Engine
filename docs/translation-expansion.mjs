import { createEverydayModel, MAX_DECODING_STEPS } from "./everyday-model.mjs";

const get = id => document.getElementById(id);
const source = get("source");
const direction = get("direction");
const status = get("status");
const tokenLimit = get("token-limit");
tokenLimit.max = MAX_DECODING_STEPS;
tokenLimit.value = MAX_DECODING_STEPS;

async function read(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error("Could not load " + path);
  return response;
}

async function loadModel(directory) {
  const [config, weights] = await Promise.all([
    read(directory + "everyday-model.json").then(response => response.json()),
    read(directory + "everyday-weights.bin").then(response => response.arrayBuffer()),
  ]);
  return createEverydayModel(config, weights);
}

function setup(models, sections) {
  const exampleIndex = { composition: 0, natural: 0 };
  const sourceLanguage = () => direction.value === "km" ? "en" : "km";

  function clear() {
    for (const id of Object.keys(models)) get(id).textContent = "—";
    get("output-details").textContent = "";
    get("reference-panel").hidden = true;
    status.textContent = "Models ready";
  }

  function compare(example) {
    clear();
    try {
      const outcomes = Object.entries(models).map(([id, model]) => {
        const result = model.predict(source.value, direction.value, tokenLimit.valueAsNumber);
        const output = get(id);
        output.lang = direction.value;
        output.textContent = result.text || "Empty output";
        return result;
      });
      const messages = [];
      if (outcomes.some(row => row.unknown)) messages.push("Some source characters are outside a model’s vocabulary.");
      if (outcomes.some(row => !row.ended)) messages.push("A model reached its output limit.");
      get("output-details").textContent = messages.join(" ");
      if (example) {
        const reference = get("reference");
        reference.lang = direction.value;
        reference.textContent = example.reference;
        const credits = get("credits");
        credits.replaceChildren();
        if (example.credits) {
          for (const [id, author] of Object.values(example.credits)) {
            const link = document.createElement("a");
            link.href = "https://tatoeba.org/en/sentences/show/" + id;
            link.textContent = author;
            if (credits.childNodes.length) credits.append(" · ");
            credits.append(link);
          }
          credits.append(" · CC BY 2.0 FR");
        }
        get("reference-panel").hidden = false;
      }
    } catch (error) {
      status.textContent = error.message;
    }
  }

  for (const [dataset, evaluation] of Object.entries(sections)) {
    for (const [key, label] of [["en-km", "English → Khmer"], ["km-en", "Khmer → English"]]) {
      const { baseline, expanded } = evaluation[key];
      const row = get(dataset).insertRow();
      for (const value of [label, baseline.exact + "/" + baseline.total, expanded.exact + "/" + expanded.total]) {
        row.insertCell().textContent = value;
      }
    }
  }

  get("translate").addEventListener("submit", event => {
    event.preventDefault();
    compare();
  });
  source.addEventListener("input", clear);
  tokenLimit.addEventListener("input", clear);
  direction.addEventListener("change", () => {
    exampleIndex.composition = 0;
    exampleIndex.natural = 0;
    source.value = "";
    source.lang = sourceLanguage();
    clear();
  });
  for (const [button, dataset] of [["example", "composition"], ["natural-example", "natural"]]) {
    get(button).addEventListener("click", () => {
      const examples = sections[dataset][sourceLanguage() + "-" + direction.value].rows;
      const row = examples[exampleIndex[dataset]++ % examples.length];
      source.value = row.source;
      compare(row);
    });
    get(button).disabled = false;
  }
  source.lang = sourceLanguage();
  get("predict").disabled = false;
  clear();
}

try {
  const [baseline, expanded, results] = await Promise.all([
    loadModel("./"), loadModel("./phrase-model/"), read("./phrase-model/results.json").then(response => response.json()),
  ]);
  setup({ baseline, expanded }, results.sections);
} catch (error) {
  status.textContent = error.message;
}
