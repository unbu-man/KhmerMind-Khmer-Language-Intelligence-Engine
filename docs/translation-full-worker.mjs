import { createSubwordTokenizer } from "./everyday-model.mjs";
import { createExperiment, LANGUAGES } from "./translation-model.mjs";

let records;
let tokenizer;

async function load() {
  const [corpus, config] = await Promise.all([
    fetch("./phrase-model/training-pairs.jsonl.gz"),
    fetch("./phrase-model/everyday-model.json"),
  ]);
  if (!corpus.ok || !config.ok) throw new Error("Could not load the 5,000-pair training data.");

  const bytes = await corpus.arrayBuffer();
  const decompressed = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const jsonl = await new Response(decompressed).text();
  records = jsonl.trim().split("\n").map(line => ({ ...JSON.parse(line), kind: "text" }));
  tokenizer = createSubwordTokenizer(await config.json());
  const count = records.filter(row => row.split === "train").length;
  if (count !== 5000) throw new Error("The training dataset is incomplete.");
  self.postMessage({ type: "ready", count });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      await load();
    } else if (data.type === "train") {
      const { options, previewTarget } = data;
      if (!records || !tokenizer) throw new Error("Load the training data before starting.");
      if (!Object.hasOwn(LANGUAGES, previewTarget)) throw new Error("Choose a supported preview direction.");
      const experiment = createExperiment(records, options.seed, tokenizer);
      for (let epoch = 1; epoch <= options.epochs; epoch++) {
        const traceFirstBatch = epoch === 1
          ? trace => self.postMessage({ type: "batch-trace", trace })
          : undefined;
        const loss = experiment.trainEpoch(options, (processed, total) => {
          self.postMessage({ type: "batch", epoch, epochs: options.epochs, processed, total });
        }, traceFirstBatch);
        self.postMessage({
          type: "progress", epoch, epochs: options.epochs, loss,
          heldOutLoss: experiment.heldOutLoss(), preview: experiment.preview(previewTarget),
        });
      }
      self.postMessage({ type: "finished", scores: experiment.evaluate().scores });
    }
  } catch (error) {
    self.postMessage({ type: "error", message: error.message, action: data.type });
  }
};
