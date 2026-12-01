import { CharacterModel, START, END, UNK, random, trainEpoch } from "./model.mjs";

const SEPARATOR = "⟨translate⟩";
export const LANGUAGES = Object.freeze({ km: "Khmer", en: "English" });
export const DEFAULTS = Object.freeze({ epochs: 40, rate: .004, seed: 37, batch: 4 });
const ARCHITECTURE = { layers: 1, width: 24, heads: 2, hidden: 32 };

function normalize(text) {
  return text.normalize("NFC").trim().replace(/\s+/gu, " ");
}

export function characterError(prediction, reference) {
  const hypothesis = Array.from(normalize(prediction));
  const target = Array.from(normalize(reference));
  let previous = target.map((_, index) => index + 1);
  previous.unshift(0);
  for (const [i, character] of hypothesis.entries()) {
    const next = [i + 1];
    for (const [j, expected] of target.entries()) {
      next.push(Math.min(next[j] + 1, previous[j + 1] + 1, previous[j] + Number(character !== expected)));
    }
    previous = next;
  }
  return previous[target.length] / target.length;
}

export function createExperiment(records, seed = DEFAULTS.seed, tokenizer) {
  const pairs = records.filter(row => row.kind === "text");
  const training = pairs.filter(row => row.split === "train");
  const heldOut = pairs.filter(row => row.split === "test");
  const validation = pairs.filter(row => row.split === "validation");
  const alphabet = [START, END, UNK, SEPARATOR, ...Object.keys(LANGUAGES)];
  const seen = new Set();
  const heldOutSeen = new Set();
  for (const { km, en, split } of pairs) {
    const set = split === "train" ? seen : heldOutSeen;
    for (const text of [km, en]) {
      const value = normalize(text);
      if (!value || set.has(value)) throw new Error("Empty or duplicate translation sentence.");
      set.add(value);
    }
  }
  if (!training.length || !heldOut.length || [...heldOutSeen].some(text => seen.has(text))) {
    throw new Error("Use separate, nonempty training and test sets.");
  }

  const encodeChars = text => Array.from(normalize(text));
  const firstCharacter = alphabet.length;
  alphabet.push(...(tokenizer ? tokenizer.symbols.slice(firstCharacter) : [...new Set([...seen].flatMap(encodeChars))].sort()));
  const vocabulary = new Map(alphabet.map((char, index) => [char, index]));
  const id = token => vocabulary.get(token);
  const encode = text => tokenizer
    ? tokenizer.encode(normalize(text), id(UNK))
    : encodeChars(text).map(char => id(char) ?? id(UNK));
  const prefix = (text, target) => [id(START), id(target), ...encode(text), id(SEPARATOR)];
  const examples = rows => rows.flatMap(row => [
    { source: row.km, reference: row.en, target: "en" },
    { source: row.en, reference: row.km, target: "km" },
  ]).map(example => ({
    ...example, tokens: [...prefix(example.source, example.target), ...encode(example.reference), id(END)],
  }));
  const train = examples(training);
  const test = examples(heldOut);
  const monitor = validation.length ? examples(validation) : test;
  // Fix the context from training data plus room for new input.
  const context = Math.max(192, ...train.map(({ tokens }) => tokens.length - 1));
  const model = new CharacterModel(alphabet.length, context, seed, ARCHITECTURE);
  const firstTarget = tokens => tokens.indexOf(id(SEPARATOR)) + 1;
  const rng = random(seed);

  function translate(source, target) {
    if (!Object.hasOwn(LANGUAGES, target)) throw new Error("Choose a supported target language.");
    if (!normalize(source)) throw new Error("Enter a sentence to translate.");
    const tokens = prefix(source, target);
    if (tokens.length >= context) throw new Error("That sentence exceeds the model context.");
    const unknown = tokens.slice(2, -1).filter(token => token === id(UNK)).length;
    const output = [];
    let ended = false;
    const limit = Math.min(96, context - tokens.length + 1);
    for (let t = 0; t < limit; t++) {
      const probabilities = model.probabilities(tokens, 1);
      let best = id(END);
      for (let i = firstCharacter; i < alphabet.length; i++) {
        if (probabilities[i] > probabilities[best]) best = i;
      }
      if (best === id(END)) {
        ended = true;
        break;
      }
      tokens.push(best);
      output.push(alphabet[best]);
    }
    return { text: tokenizer ? output.join("").trim() : output.join(""), unknown, ended };
  }

  function loss(examples) {
    let total = 0;
    let targets = 0;
    for (const { tokens } of examples) {
      const start = firstTarget(tokens);
      const count = tokens.length - start;
      total += model.loss(tokens, 0, start) * count;
      targets += count;
    }
    return total / targets;
  }

  const trainingTokens = train.map(row => row.tokens);

  function evaluate() {
    const predictions = test.map(({ source, reference, target }) => {
      const output = translate(source, target);
      return { source, reference, target, ...output, exact: output.ended && normalize(output.text) === normalize(reference) };
    });
    const scores = Object.fromEntries(Object.keys(LANGUAGES).map(target => {
      const subset = predictions.filter(row => row.target === target);
      const meanCharacterError = subset.reduce((sum, row) => sum + characterError(row.text, row.reference), 0) / subset.length;
      return [target, { exact: subset.filter(row => row.exact).length, total: subset.length, meanCharacterError }];
    }));
    return { scores, predictions };
  }

  return {
    model, trainingPairs: training.length, testPairs: heldOut.length, translate, evaluate, loss: () => loss(train),
    heldOutLoss: () => loss(monitor),
    preview(target) {
      const { source, reference } = (monitor.find(row => row.target === target));
      return { source, reference, target, ...translate(source, target) };
    },
    trainEpoch({ rate, batch }, onProgress, onTrace) {
      const describeBatch = onTrace && (({ window, ...trace }) => {
        const { source, reference, target } = train.find(row => row.tokens === window);
        const start = firstTarget(window);
        onTrace({
          ...trace, source, reference, target, rate, sourceTokens: window.slice(2, start - 1).map(i => alphabet[i]),
          targetPiece: alphabet[window[start]], prefixLength: start,
          attention: trace.attention.map(({ token, weight }) => ({ piece: alphabet[token], weight })),
          width: model.architecture.width, hidden: model.architecture.hidden, heads: model.architecture.heads,
          parameters: model.parameterCount, vocabSize: model.vocabularySize,
        });
      });
      return trainEpoch(model, trainingTokens, rate, rng, batch, firstTarget, onProgress, describeBatch);
    },
  };
}
