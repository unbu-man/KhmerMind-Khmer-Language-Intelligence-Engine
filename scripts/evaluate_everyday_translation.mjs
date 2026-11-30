import { readFile, writeFile } from "node:fs/promises";
import { createExperiment, characterError } from "../docs/translation-model.mjs";
import { createEverydayModel } from "../docs/everyday-model.mjs";

const [pairs, modelDir, report] = process.argv.slice(2);
const jsonl = async file => (await readFile(file, "utf8")).trim().split("\n").map(JSON.parse);
const json = async file => JSON.parse(await readFile(file, "utf8"));
const records = await jsonl(pairs);
const config = await json(modelDir + "/everyday-model.json");
const weights = await readFile(modelDir + "/everyday-weights.bin");
const current = createEverydayModel(config, Uint8Array.from(weights).buffer);

const oldRecords = await jsonl(new URL("../docs/translation-pairs.jsonl", import.meta.url));
const saved = await json(new URL("../docs/translation-checkpoint.json", import.meta.url));
const old = createExperiment(oldRecords, saved.options.seed);
old.model.load(saved.weights);

const normalize = text => text.normalize("NFC").trim().replace(/\s+/gu, " ").toLowerCase();
const oldPhrases = new Set(oldRecords.filter(row => row.kind === "text").flatMap(row => [row.km, row.en]).map(normalize));
const test = records.filter(row => row.split === "test" && ![row.km, row.en].some(text => oldPhrases.has(normalize(text))));
const directions = {};
for (const [source, target] of [["en", "km"], ["km", "en"]]) {
  const rows = test.map(pair => ({
    source: pair[source], reference: pair[target], credits: pair.credits,
    baseline: old.translate(pair[source], target),
    model: current.predict(pair[source], target),
  }));
  const metrics = key => ({
    exact: rows.filter(row => row[key].ended && normalize(row[key].text) === normalize(row.reference)).length,
    meanCharacterError: rows.reduce((sum, row) => sum + characterError(row[key].text, row.reference), 0) / rows.length,
    total: rows.length,
  });
  directions[source + "-" + target] = { baseline: metrics("baseline"), model: metrics("model"), rows };
}
const summary = { splits: Object.fromEntries(["train", "validation", "test"].map(
  split => [split, records.filter(row => row.split === split).length],
)), directions };
await writeFile(report, JSON.stringify(summary, null, 2) + "\n");
for (const [direction, { baseline, model }] of Object.entries(directions)) console.log(direction, { baseline, model });
