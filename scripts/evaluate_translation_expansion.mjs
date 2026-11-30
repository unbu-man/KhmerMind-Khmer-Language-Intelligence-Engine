import { resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { readFile, writeFile } from "node:fs/promises";
import { createEverydayModel } from "../docs/everyday-model.mjs";
import { characterError } from "../docs/translation-model.mjs";

const [corpus, expandedDir, report] = process.argv.slice(2);
const json = async path => JSON.parse(await readFile(path, "utf8"));

async function loadModel(directory) {
  const [config, weights] = await Promise.all([
    json(new URL("everyday-model.json", directory)),
    readFile(new URL("everyday-weights.bin", directory)),
  ]);
  return createEverydayModel(config, Uint8Array.from(weights).buffer);
}

const clean = text => text.normalize("NFC").replaceAll("\u200b", "").toLowerCase()
  .replace(/[០-៩]/gu, c => String(c.codePointAt(0) - 0x17e0));
const normalized = text => clean(text).replace(/[^\p{L}\p{M}\p{N}]/gu, "");
const numbers = text => clean(text).match(/[0-9]+/g) ?? [];
const negative = {
  en: /\b(?:not|never|no)\b|n['’]t\b/iu,
  km: /មិន|អត់/u,
};

function summarize(rows, variant, target) {
  let exact = 0;
  let error = 0;
  const checks = Object.fromEntries(["number", "negation", "place"].map(key => [key, { passed: 0, total: 0 }]));
  const score = (key, passed) => {
    checks[key].total++;
    checks[key].passed += Number(passed);
  };
  for (const row of rows) {
    const { text, ended } = row[variant];
    const reference = row.reference;
    exact += Number(ended && normalized(text) === normalized(reference));
    error += characterError(text, reference);
    if (!row.checks) continue;
    const expectedNumbers = numbers(reference);
    if (expectedNumbers.length) score("number", JSON.stringify(numbers(text)) === JSON.stringify(expectedNumbers));
    if (row.checks.negation !== null) score("negation", !!text.trim() && negative[target].test(text) === row.checks.negation);
    const places = row.checks.places[target];
    if (places.length) score("place", places.every(place => normalized(text).includes(normalized(place))));
  }
  return { exact, meanCharacterError: error / rows.length, total: rows.length, checks };
}

const rows = (await readFile(corpus, "utf8")).trim().split("\n").map(JSON.parse);
const baseline = await loadModel(new URL("../docs/", import.meta.url));
const expanded = await loadModel(pathToFileURL(resolve(expandedDir) + sep));
const sections = {};
for (const [name, filter] of [
  ["composition", row => row.origin === "synthetic"],
  ["natural", row => row.origin !== "synthetic"],
]) {
  const test = rows.filter(row => row.split === "test" && filter(row));
  sections[name] = {};
  for (const [source, target] of [["en", "km"], ["km", "en"]]) {
    const predictions = test.map(row => ({
      source: row[source], reference: row[target], domain: row.domain, checks: row.checks, credits: row.credits,
      baseline: baseline.predict(row[source], target),
      expanded: expanded.predict(row[source], target),
    }));
    sections[name][source + "-" + target] = {
      baseline: summarize(predictions, "baseline", target),
      expanded: summarize(predictions, "expanded", target),
      rows: predictions,
    };
  }
}
const summary = { splits: Object.fromEntries(["train", "validation", "test"].map(
  split => [split, rows.filter(row => row.split === split).length],
)), sections };
await writeFile(report, JSON.stringify(summary, null, 2) + "\n");
for (const [section, directions] of Object.entries(sections)) {
  for (const [direction, { baseline, expanded }] of Object.entries(directions)) {
    console.log(section, direction, JSON.stringify({ baseline, expanded }));
  }
}
