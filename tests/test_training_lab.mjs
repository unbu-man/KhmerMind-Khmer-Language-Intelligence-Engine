import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { CharacterModel, makeWindows, measure, prepareCorpus, probe, random, trainEpoch } from "../docs/model.mjs";

const path = name => new URL(name, import.meta.url);
const records = readFileSync(path("../docs/corpus.jsonl"), "utf8")
  .trim().split("\n").map(JSON.parse);
const corpus = prepareCorpus(records);

test("future characters do not change predictions at earlier positions", () => {
  const model = new CharacterModel(8, 4);
  const first = model.forward([0, 4, 5]).logits;
  const second = model.forward([0, 4, 6]).logits;
  assert.deepEqual(first.slice(0, 16), second.slice(0, 16));
});

test("manual gradients match finite differences across two blocks", () => {
  const model = new CharacterModel(8, 4, 19, { layers: 2, width: 8, heads: 4, hidden: 12 });
  const sequence = [0, 4, 6, 5, 1];
  model.loss(sequence, true);
  const epsilon = 1e-5;
  for (const [name, { values, grad }] of Object.entries(model.params)) {
    const index = grad.reduce((best, value, offset) =>
      Math.abs(value) > Math.abs(grad[best]) ? offset : best, 0);
    assert.ok(Math.abs(grad[index]) > 0, name);
    const initial = values[index];
    values[index] = initial + epsilon;
    const high = model.loss(sequence);
    values[index] = initial - epsilon;
    const low = model.loss(sequence);
    values[index] = initial;
    assert.ok(Math.abs(grad[index] - (high - low) / (2 * epsilon)) < 1e-6, name);
  }
});

test("checkpoint and fresh training reproduce the held-out loss", () => {
  const checkpoint = JSON.parse(readFileSync(path("../docs/sample.json"), "utf8"));
  const model = new CharacterModel(corpus.alphabet.length, checkpoint.context);
  const training = makeWindows(corpus.training, checkpoint.context);
  const validation = makeWindows(corpus.validation, checkpoint.context);
  const rng = random(32);
  assert.equal(corpus.training.length, 24);
  assert.equal(corpus.validation.length, 6);
  for (const reference of checkpoint.history) {
    if (reference.epoch > 0) trainEpoch(model, training, checkpoint.rate, rng);
    assert.ok(Math.abs(measure(model, training) - reference.train) < 1e-10);
    assert.ok(Math.abs(measure(model, validation) - reference.validation) < 1e-10);
  }
  model.load(checkpoint.weights);
  assert.ok(Math.abs(measure(model, validation) - checkpoint.history.at(-1).validation) < 1e-5);
  assert.equal(probe(model, corpus, "ហាងត្រូវ", .8).next.length, 8);
});
