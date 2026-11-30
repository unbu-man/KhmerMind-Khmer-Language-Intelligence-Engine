import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { CharacterModel } from "../docs/model.mjs";
import { createExperiment, DEFAULTS } from "../docs/translation-model.mjs";

test("translation loss ignores source labels but learns from source conditioning", () => {
  const model = new CharacterModel(8, 8);
  const tokens = [0, 4, 6, 3, 7, 1];
  model.loss(tokens, 1, 4);
  const { values, grad } = model.params.embedding;
  const index = 6 * model.architecture.width;
  const original = values[index];
  const epsilon = 1e-5;
  values[index] = original + epsilon;
  const plus = model.loss(tokens, 0, 4);
  values[index] = original - epsilon;
  const minus = model.loss(tokens, 0, 4);
  values[index] = original;
  assert.ok(Math.abs(grad[index]) > 1e-8);
  assert.ok(Math.abs(grad[index] - (plus - minus) / (2 * epsilon)) < 1e-7);

  const actual = model.loss(tokens, 0, 4);
  const targetCharacter = model.probabilities(tokens.slice(0, 4), 1)[7];
  const end = model.probabilities(tokens.slice(0, 5), 1)[1];
  assert.ok(Math.abs(actual + (Math.log(targetCharacter) + Math.log(end)) / 2) < 1e-12);
});

test("the published checkpoint reproduces held-out predictions in both directions", async () => {
  const read = path => readFile(new URL(path, import.meta.url), "utf8");
  const [corpus, hosted, checkpoint] = await Promise.all([
    read("../data/tokenization_pairs.jsonl"),
    read("../docs/translation-pairs.jsonl"),
    read("../docs/translation-checkpoint.json"),
  ]);
  assert.equal(hosted, corpus);
  const records = corpus.trim().split("\n").map(line => JSON.parse(line));
  const saved = JSON.parse(checkpoint);
  assert.deepEqual(saved.options, DEFAULTS);
  const experiment = createExperiment(records, saved.options.seed);
  assert.equal(experiment.trainingPairs, 24);
  assert.equal(experiment.testPairs, 12);
  assert.equal(experiment.loss(), saved.initialLoss);
  experiment.model.load(saved.weights);
  assert.ok(experiment.loss() < saved.initialLoss);
  assert.deepEqual(experiment.evaluate(), saved.results);
  const example = saved.results.predictions[0];
  assert.ok(experiment.translate(example.source + "🧪", example.target).unknown > 0);
});
