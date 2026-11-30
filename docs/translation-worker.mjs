import { createExperiment } from "./translation-model.mjs";

let records;
let experiment;

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load" || data.type === "train") {
      const options = data.options;
      if (data.type === "load") {
        const [corpus, checkpoint] = await Promise.all([
          fetch("./translation-pairs.jsonl"), fetch("./translation-checkpoint.json"),
        ]);
        if (!corpus.ok || !checkpoint.ok) throw new Error("Could not load the translation experiment.");
        records = (await corpus.text()).trim().split("\n").map(line => JSON.parse(line));
        const saved = await checkpoint.json();
        experiment = createExperiment(records, saved.options.seed);
        experiment.model.load(saved.weights);
        self.postMessage({ type: "ready", ...saved.results });
        return;
      }
      experiment = createExperiment(records, options.seed);
      for (let epoch = 1; epoch <= options.epochs; epoch++) {
        experiment.trainEpoch(options);
        const update = { type: "progress", epoch, epochs: options.epochs, loss: experiment.loss() };
        if (data.previewTarget) {
          update.heldOutLoss = experiment.heldOutLoss();
          update.preview = experiment.preview(data.previewTarget);
        }
        self.postMessage(update);
      }
      self.postMessage({ type: "ready", ...experiment.evaluate() });
    } else if (data.type === "training-example") {
      const row = records.find(pair => pair.id === "train_text_17" && pair.split === "train");
      if (!row) throw new Error("The training example is unavailable.");
      const source = data.target === "en" ? row.km : row.en;
      const reference = row[data.target];
      self.postMessage({ type: "training-example", source, reference, ...experiment.translate(source, data.target) });
    } else if (data.type === "translate") {
      self.postMessage({ type: "result", ...experiment.translate(data.source, data.target) });
    }
  } catch (error) {
    self.postMessage({ type: "error", message: error.message, action: data.type });
  }
};
