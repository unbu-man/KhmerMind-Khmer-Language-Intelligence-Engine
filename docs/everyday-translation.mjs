import { createEverydayModel } from "./everyday-model.mjs";

const element = id => document.getElementById(id);
const read = async file => {
  const response = await fetch(new URL(file, import.meta.url));
  if (!response.ok) throw new Error("Could not load " + file);
  return response;
};

const source = element("source");
const direction = element("direction");
const output = element("output");
const details = element("output-details");
const status = element("status");
let model;
let scores;
let index = 0;

const sourceLanguage = () => direction.value === "km" ? "en" : "km";
const currentRows = () => scores[sourceLanguage() + "-" + direction.value].rows;

function clear() {
  output.textContent = "—";
  details.textContent = "";
  status.textContent = model ? "Model ready" : "Loading model…";
  element("reference-panel").hidden = true;
}

function translate() {
  clear();
  try {
    const result = model.predict(source.value, direction.value);
    output.lang = direction.value;
    output.textContent = result.text || "The model returned an empty translation.";
    details.textContent = [
      result.unknown ? result.unknown + " source characters were outside the vocabulary." : "",
      result.ended ? "" : "The model reached its output limit.",
    ].filter(Boolean).join(" ");
    return true;
  } catch (error) {
    status.textContent = error.message;
    return false;
  }
}

function showExample() {
  const rows = currentRows();
  const row = rows[index++ % rows.length];
  source.value = row.source;
  if (!translate()) return;
  const reference = element("reference");
  reference.lang = direction.value;
  reference.textContent = row.reference;

  const credits = element("credits");
  credits.replaceChildren();
  for (const language of [sourceLanguage(), direction.value]) {
    const [id, author] = row.credits[language];
    const link = document.createElement("a");
    link.href = "https://tatoeba.org/en/sentences/show/" + id;
    link.textContent = author;
    if (credits.childNodes.length) credits.append(" · ");
    credits.append(link);
  }
  credits.append(" · CC BY 2.0 FR");
  element("reference-panel").hidden = false;
}

element("translate").addEventListener("submit", event => {
  event.preventDefault();
  if (model) translate();
});
source.addEventListener("input", clear);
element("example").addEventListener("click", showExample);
direction.addEventListener("change", () => {
  source.lang = sourceLanguage();
  source.value = "";
  index = 0;
  clear();
});

try {
  const [config, weights, results] = await Promise.all([
    read("./everyday-model.json").then(response => response.json()),
    read("./everyday-weights.bin").then(response => response.arrayBuffer()),
    read("./everyday-results.json").then(response => response.json()),
  ]);
  model = createEverydayModel(config, weights);
  scores = results.directions;
  for (const [key, label] of [["en-km", "English → Khmer"], ["km-en", "Khmer → English"]]) {
    const { baseline, model } = scores[key];
    const row = element("scores").insertRow();
    for (const value of [
      label, (100 * baseline.meanCharacterError).toFixed(1) + "%",
      (100 * model.meanCharacterError).toFixed(1) + "%", model.exact + "/" + model.total,
    ]) {
      row.insertCell().textContent = value;
    }
  }
  source.lang = sourceLanguage();
  element("predict").disabled = false;
  element("example").disabled = false;
  status.textContent = "Model ready";
} catch (error) {
  status.textContent = error.message;
}
