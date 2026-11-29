import { CharacterModel, makeWindows, measure, prepareCorpus, probe, random, trainEpoch } from "./model.mjs";

let corpus;
let model;
let active = 0;
let prompt = "ហាងត្រូវ";
let temperature = 0.8;
let length = 44;

async function getData(path, asText = false) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path}.`);
  return asText ? response.text() : response.json();
}

function publishProbe() {
  if (model) postMessage({ type: "prediction", ...probe(model, corpus, prompt, temperature, length) });
}

function updateModel(context, seed, architecture) {
  model = new CharacterModel(corpus.alphabet.length, context, seed, architecture);
  postMessage({ type: "model", parameters: model.parameterCount, context, ...model.architecture });
}

function start(settings) {
  const run = ++active;
  updateModel(settings.context, settings.seed, settings.architecture);
  const train = makeWindows(corpus.training, settings.context);
  const validation = makeWindows(corpus.validation, settings.context);
  const rng = random(settings.seed + 13);
  let epoch = 0;
  const report = () => {
    postMessage({ type: "epoch", epoch, train: measure(model, train), validation: measure(model, validation) });
    publishProbe();
  };
  report();
  function step() {
    if (run !== active) return;
    try {
      trainEpoch(model, train, settings.rate, rng, settings.batch);
      epoch++;
      report();
      if (epoch < settings.epochs) setTimeout(step, 65);
      else postMessage({ type: "status", text: "Training complete" });
    } catch (error) {
      postMessage({ type: "error", text: error.message });
    }
  }
  setTimeout(step, 120);
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      const input = await getData("./corpus.jsonl", true);
      corpus = prepareCorpus(input.trim().split("\n").map(line => JSON.parse(line)));
      updateModel(16);
      postMessage({
        type: "ready", training: corpus.training.length, validation: corpus.validation.length,
        characters: corpus.alphabet.length,
      });
      publishProbe();
    } else if (data.type === "prompt") {
      ({ prompt, temperature, length } = data);
      publishProbe();
    } else if (data.type === "start") {
      start(data);
    } else if (data.type === "stop") {
      active++;
      postMessage({ type: "status", text: "Training stopped" });
    } else if (data.type === "sample") {
      const request = ++active;
      const sample = await getData("./sample.json");
      if (request !== active) return;
      updateModel(sample.context);
      model.load(sample.weights);
      postMessage({ type: "sample", context: sample.context, rate: sample.rate, history: sample.history });
      publishProbe();
      postMessage({ type: "status", text: "Trained sample loaded" });
    }
  } catch (error) {
    postMessage({ type: "error", text: error.message });
  }
};
