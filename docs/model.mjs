// A single causal Transformer block with explicit forward and backward passes.
export const DEFAULT_ARCHITECTURE = Object.freeze({ layers: 1, width: 16, heads: 2, hidden: 24 });
export const START = "⟨start⟩";
export const END = "⟨end⟩";
export const UNK = "�";

export function random(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function project(input, matrix, rows, width, nextWidth) {
  const output = new Float64Array(rows * nextWidth);
  for (let t = 0; t < rows; t++) {
    for (let i = 0; i < width; i++) {
      const x = input[t * width + i];
      for (let j = 0; j < nextWidth; j++) {
        output[t * nextWidth + j] += x * matrix[i * nextWidth + j];
      }
    }
  }
  return output;
}

function projectBack(input, matrix, grad, matrixGrad, rows, width, nextWidth) {
  const inputGrad = new Float64Array(rows * width);
  for (let t = 0; t < rows; t++) {
    for (let i = 0; i < width; i++) {
      const x = input[t * width + i];
      let dx = 0;
      for (let j = 0; j < nextWidth; j++) {
        const g = grad[t * nextWidth + j];
        dx += g * matrix[i * nextWidth + j];
        matrixGrad[i * nextWidth + j] += x * g;
      }
      inputGrad[t * width + i] = dx;
    }
  }
  return inputGrad;
}

function residual(left, right) {
  return left.map((value, index) => value + right[index]);
}

function softmax(values, start, end) {
  let peak = -Infinity;
  for (let i = start; i < end; i++) peak = Math.max(peak, values[i]);
  let sum = 0;
  for (let i = start; i < end; i++) {
    values[i] = Math.exp(values[i] - peak);
    sum += values[i];
  }
  for (let i = start; i < end; i++) values[i] /= sum;
}

function causalAttention(q, k, v, length, width, heads) {
  const headWidth = width / heads;
  const scale = 1 / Math.sqrt(headWidth);
  const mixed = new Float64Array(length * width);
  const weights = new Float64Array(heads * length * length);
  for (let head = 0; head < heads; head++) {
    for (let i = 0; i < length; i++) {
      const row = (head * length + i) * length;
      const query = i * width + head * headWidth;
      for (let j = 0; j <= i; j++) {
        const key = j * width + head * headWidth;
        for (let d = 0; d < headWidth; d++) weights[row + j] += q[query + d] * k[key + d] * scale;
      }
      softmax(weights, row, row + i + 1);
      for (let j = 0; j <= i; j++) {
        const value = j * width + head * headWidth;
        for (let d = 0; d < headWidth; d++) mixed[query + d] += weights[row + j] * v[value + d];
      }
    }
  }
  return { mixed, weights };
}

function attentionBack(q, k, v, weights, grad, length, width, heads) {
  const headWidth = width / heads;
  const scale = 1 / Math.sqrt(headWidth);
  const gradients = [q, k, v].map(input => new Float64Array(input.length));
  const [dq, dk, dv] = gradients;
  const dWeights = new Float64Array(length);
  for (let head = 0; head < heads; head++) {
    for (let i = 0; i < length; i++) {
      const row = (head * length + i) * length;
      const query = i * width + head * headWidth;
      let dot = 0;
      for (let j = 0; j <= i; j++) {
        const key = j * width + head * headWidth;
        let dw = 0;
        for (let d = 0; d < headWidth; d++) {
          dw += grad[query + d] * v[key + d];
          dv[key + d] += weights[row + j] * grad[query + d];
        }
        dWeights[j] = dw;
        dot += weights[row + j] * dw;
      }
      for (let j = 0; j <= i; j++) {
        const key = j * width + head * headWidth;
        const dScore = scale * weights[row + j] * (dWeights[j] - dot);
        for (let d = 0; d < headWidth; d++) {
          dq[query + d] += dScore * k[key + d];
          dk[key + d] += dScore * q[query + d];
        }
      }
    }
  }
  return gradients;
}

export class CharacterModel {
  constructor(vocabularySize, context, seed = 19, architecture = DEFAULT_ARCHITECTURE) {
    this.vocabularySize = vocabularySize;
    this.context = context;
    this.architecture = { ...architecture };
    const { layers, width, heads, hidden } = architecture;
    if (!Number.isInteger(layers) || layers < 1 || !Number.isInteger(width) || width < 1 ||
        !Number.isInteger(heads) || heads < 1 || width % heads !== 0 ||
        !Number.isInteger(hidden) || hidden < 1 || !Number.isInteger(context) || context < 1) {
      throw new Error("Use positive model sizes and a width divisible by the number of heads.");
    }
    const rng = random(seed);
    this.params = {};
    const matrix = (name, rows, columns, scale) => {
      const values = Float64Array.from({ length: rows * columns }, () => (2 * rng() - 1) * scale);
      this.params[name] = {
        values, grad: new Float64Array(values.length),
        mean: new Float64Array(values.length), variance: new Float64Array(values.length),
      };
    };
    matrix("embedding", vocabularySize, width, .24);
    matrix("position", context, width, .10);
    for (let layer = 0; layer < layers; layer++) {
      for (const name of ["query", "key", "value", "combine"]) {
        matrix(this.layerKey(layer, name), width, width, 1 / Math.sqrt(width));
      }
      matrix(this.layerKey(layer, "expand"), width, hidden, 1 / Math.sqrt(width));
      matrix(this.layerKey(layer, "reduce"), hidden, width, 1 / Math.sqrt(hidden));
    }
    matrix("head", width, vocabularySize, 1 / Math.sqrt(width));
    this.step = 0;
  }

  layerKey(index, name) {
    return index === 0 ? name : "layer" + index + "_" + name;
  }

  get parameterCount() {
    return Object.values(this.params).reduce((total, param) => total + param.values.length, 0);
  }

  forward(tokens) {
    if (!tokens.length || tokens.length > this.context) throw new Error("Invalid input context.");
    const length = tokens.length;
    const p = this.params;
    const { layers, width, heads, hidden } = this.architecture;
    let x = new Float64Array(length * width);
    for (let i = 0; i < length; i++) {
      for (let d = 0; d < width; d++) {
        x[i * width + d] = p.embedding.values[tokens[i] * width + d] + p.position.values[i * width + d];
      }
    }
    const states = [];
    for (let layer = 0; layer < layers; layer++) {
      const matrix = name => p[this.layerKey(layer, name)].values;
      const [q, k, v] = ["query", "key", "value"].map(
        name => project(x, matrix(name), length, width, width)
      );
      const { mixed, weights } = causalAttention(q, k, v, length, width, heads);
      const y = residual(x, project(mixed, matrix("combine"), length, width, width));
      const activation = project(y, matrix("expand"), length, width, hidden).map(value => Math.max(value, 0));
      const z = residual(y, project(activation, matrix("reduce"), length, hidden, width));
      states.push({ x, q, k, v, mixed, weights, y, activation });
      x = z;
    }
    const logits = project(x, p.head.values, length, width, this.vocabularySize);
    return { x, states, logits };
  }

  loss(window, gradientScale = 0, firstTarget = 1, trace) {
    const tokens = window.slice(0, -1);
    const length = tokens.length;
    const size = this.vocabularySize;
    const state = this.forward(tokens);
    const grad = state.logits;
    const targetCount = window.length - firstTarget;
    if (trace) {
      const { heads } = this.architecture;
      const query = firstTarget - 1;
      const weights = state.states[0].weights;
      trace.attention = Array.from({ length: heads }, (_, head) => {
        const offset = (head * length + query) * length;
        let position = 0;
        for (let i = 1; i <= query; i++) {
          if (weights[offset + i] > weights[offset + position]) position = i;
        }
        return { token: tokens[position], weight: weights[offset + position] };
      });
    }
    grad.fill(0, 0, (firstTarget - 1) * size);
    let loss = 0;
    for (let t = firstTarget - 1; t < length; t++) {
      const start = t * size;
      const expected = start + window[t + 1];
      softmax(grad, start, start + size);
      if (trace && t === firstTarget - 1) trace.targetProbability = grad[expected];
      loss -= Math.log(Math.max(grad[expected], Number.MIN_VALUE));
      grad[expected] -= 1;
    }
    if (gradientScale) this.backward(tokens, state, grad.map(x => gradientScale * x / targetCount));
    return loss / targetCount;
  }

  backward(tokens, state, grad) {
    const length = tokens.length;
    const projectGradient = (name, input, out, before, after) => {
      const param = this.params[name];
      return projectBack(input, param.values, out, param.grad, length, before, after);
    };
    const { width, heads, hidden } = this.architecture;
    let dx = projectGradient("head", state.x, grad, width, this.vocabularySize);
    for (let layer = state.states.length - 1; layer >= 0; layer--) {
      const { x, q, k, v, mixed, weights, y, activation } = state.states[layer];
      const layerGradient = (name, input, out, before, after) =>
        projectGradient(this.layerKey(layer, name), input, out, before, after);
      const dHidden = layerGradient("reduce", activation, dx, hidden, width)
        .map((value, index) => activation[index] > 0 ? value : 0);
      const dy = residual(dx, layerGradient("expand", y, dHidden, width, hidden));
      const dMixed = layerGradient("combine", mixed, dy, width, width);
      const [dq, dk, dv] = attentionBack(q, k, v, weights, dMixed, length, width, heads);
      dx = dy;
      for (const [name, g] of [["query", dq], ["key", dk], ["value", dv]]) {
        const addition = layerGradient(name, x, g, width, width);
        for (let i = 0; i < dx.length; i++) dx[i] += addition[i];
      }
    }
    const { embedding, position } = this.params;
    for (let t = 0; t < length; t++) {
      for (let d = 0; d < width; d++) {
        embedding.grad[tokens[t] * width + d] += dx[t * width + d];
        position.grad[t * width + d] += dx[t * width + d];
      }
    }
  }

  train(windows, rate, firstTarget = () => 1, trace) {
    const before = trace ? this.snapshot() : null;
    for (const param of Object.values(this.params)) param.grad.fill(0);
    const targets = windows.reduce((sum, window) => sum + window.length - firstTarget(window), 0);
    let totalLoss = 0;
    for (const [index, window] of windows.entries()) {
      const start = firstTarget(window);
      const count = window.length - start;
      totalLoss += this.loss(window, count / targets, start, index === 0 ? trace : undefined) * count;
    }
    this.step++;
    const mCorrection = 1 - .9 ** this.step;
    const vCorrection = 1 - .999 ** this.step;
    for (const { values, grad, mean, variance } of Object.values(this.params)) {
      for (let i = 0; i < values.length; i++) {
        const g = Math.max(-1, Math.min(1, grad[i]));
        mean[i] = .9 * mean[i] + .1 * g;
        variance[i] = .999 * variance[i] + .001 * g * g;
        values[i] -= rate * (mean[i] / mCorrection) / (Math.sqrt(variance[i] / vCorrection) + 1e-8);
      }
    }
    if (trace) {
      trace.changed = 0;
      let squaredNorm = 0;
      for (const [name, { values, grad }] of Object.entries(this.params)) {
        for (let i = 0; i < values.length; i++) {
          trace.changed += Number(values[i] !== before[name][i]);
          squaredNorm += grad[i] ** 2;
        }
      }
      trace.gradientNorm = Math.sqrt(squaredNorm);
    }
    return { totalLoss, targets };
  }

  probabilities(tokens, temperature) {
    const { logits } = this.forward(tokens.slice(-this.context));
    const values = logits.slice(-this.vocabularySize).map(value => value / temperature);
    softmax(values, 0, values.length);
    return values;
  }

  snapshot() {
    return Object.fromEntries(Object.entries(this.params).map(([name, { values }]) => [name, Array.from(values)]));
  }

  load(snapshot) {
    for (const [name, { values }] of Object.entries(this.params)) {
      if (snapshot[name]?.length !== values.length || !snapshot[name].every(Number.isFinite)) {
        throw new Error("Checkpoint is incompatible with the model.");
      }
      values.set(snapshot[name]);
    }
  }
}

export function prepareCorpus(records) {
  const clean = text => Array.from(text.normalize("NFC").replace(/\s+/gu, ""));
  const chars = records.filter(row => row.split === "train").flatMap(row => clean(row.text));
  const alphabet = [START, END, UNK, ...Array.from(new Set(chars)).sort()];
  const vocabulary = new Map(alphabet.map((char, index) => [char, index]));
  const encode = text => clean(text).map(char => vocabulary.get(char) ?? 2);
  const documents = split => records.filter(row => row.split === split)
    .map(row => [0, ...encode(row.text), 1]);
  return { alphabet, encode, training: documents("train"), validation: documents("validation") };
}

export function makeWindows(documents, context) {
  return documents.flatMap(doc => {
    const windows = [];
    for (let p = 0; p < doc.length - 1; p += context) windows.push(doc.slice(p, p + context + 1));
    return windows;
  });
}

export function measure(model, windows) {
  let total = 0;
  let count = 0;
  for (const window of windows) {
    total += model.loss(window) * (window.length - 1);
    count += window.length - 1;
  }
  return total / count;
}

export function trainEpoch(model, windows, rate, rng, batch = 1, firstTarget, onProgress, onTrace) {
  const shuffled = [...windows];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  let loss = 0;
  let targets = 0;
  let nextUpdate = 0;
  for (let i = 0; i < shuffled.length; i += batch) {
    const examples = shuffled.slice(i, i + batch);
    const trace = i === 0 && onTrace ? {} : undefined;
    const batchResult = model.train(examples, rate, firstTarget, trace);
    if (trace) onTrace({ ...trace, window: examples[0], batchSize: examples.length, ...batchResult });
    loss += batchResult.totalLoss;
    targets += batchResult.targets;
    const processed = Math.min(i + batch, shuffled.length);
    if (onProgress && (processed >= nextUpdate || processed === shuffled.length)) {
      onProgress(processed, shuffled.length);
      nextUpdate = processed + 250;
    }
  }
  return loss / targets;
}

export function probe(model, corpus, prompt, temperature, length = 44, seed = 11) {
  const tokens = [0, ...corpus.encode(prompt)];
  const first = model.probabilities(tokens, temperature);
  const next = Array.from(first, (probability, id) => ({ char: corpus.alphabet[id], probability }))
    .sort((a, b) => b.probability - a.probability).slice(0, 8);
  const rng = random(seed);
  let continuation = "";
  for (let i = 0; i < length; i++) {
    const choices = i === 0 ? first : model.probabilities(tokens, temperature);
    let cursor = rng();
    let char = choices.length - 1;
    for (let j = 0; j < choices.length; j++) {
      cursor -= choices[j];
      if (cursor <= 0) { char = j; break; }
    }
    if (char === 1 || char === 0) break;
    tokens.push(char);
    continuation += corpus.alphabet[char];
  }
  return { next, continuation };
}
