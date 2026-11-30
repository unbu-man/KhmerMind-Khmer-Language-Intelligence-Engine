import { readFile, writeFile } from "node:fs/promises";
import { createExperiment, DEFAULTS } from "../docs/translation-model.mjs";

const pairs = new URL("../data/tokenization_pairs.jsonl", import.meta.url);
const hostedPairs = new URL("../docs/translation-pairs.jsonl", import.meta.url);
const checkpoint = new URL("../docs/translation-checkpoint.json", import.meta.url);
const corpus = await readFile(pairs, "utf8");
const records = corpus.trim().split("\n").map(line => JSON.parse(line));
const experiment = createExperiment(records);
const initialLoss = experiment.loss();
for (let epoch = 1; epoch <= DEFAULTS.epochs; epoch++) experiment.trainEpoch(DEFAULTS);
const loss = experiment.loss();
const weights = Object.fromEntries(Object.entries(experiment.model.snapshot()).map(
  ([name, values]) => [name, values.map(value => Number(value.toPrecision(7)))],
));
experiment.model.load(weights);
const results = experiment.evaluate();
await writeFile(hostedPairs, corpus);
await writeFile(checkpoint, JSON.stringify({ options: DEFAULTS, initialLoss, loss, results, weights }) + "\n");
console.log({ parameters: experiment.model.parameterCount, initialLoss, loss, scores: results.scores });
