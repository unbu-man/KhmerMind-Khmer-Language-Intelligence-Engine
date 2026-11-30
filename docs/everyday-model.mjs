export const MAX_DECODING_STEPS = 80;

const START = 1;
const END = 2;
const UNKNOWN = 3;
const TARGET = { km: 4, en: 5 };

function merge(tokens, left, right, token) {
  const output = [];
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] === left && tokens[i + 1] === right) {
      output.push(token);
      i++;
    } else {
      output.push(tokens[i]);
    }
  }
  return output;
}

export function createSubwordTokenizer({ alphabet, merges }) {
  const ids = new Map(alphabet.map((char, index) => [char, index + 6]));
  const symbols = Array(6).fill("").concat(alphabet);
  for (const [left, right] of merges) symbols.push(symbols[left] + symbols[right]);
  function encode(chars, unknownId = UNKNOWN) {
    let tokens = Array.from(chars, char => ids.get(char) ?? unknownId);
    for (const [i, [left, right]] of merges.entries()) {
      tokens = merge(tokens, left, right, alphabet.length + 6 + i);
    }
    return tokens;
  }
  return { symbols, encode };
}

function affine(weights, input, bias) {
  const output = Float32Array.from(bias);
  for (let i = 0; i < output.length; i++) {
    let sum = output[i];
    const offset = i * input.length;
    for (let j = 0; j < input.length; j++) sum += weights[offset + j] * input[j];
    output[i] = sum;
  }
  return output;
}

const sigmoid = x => 1 / (1 + Math.exp(-x));

export function createEverydayModel(config, bytes) {
  const { allowed, tensors, embedding, hidden } = config;
  const weights = Object.fromEntries(Object.entries(tensors).map(([name, { offset, size, scale }]) => {
    if (offset + size > bytes.byteLength) throw new Error("The model weights are incomplete.");
    const packed = new Int8Array(bytes, offset, size);
    return [name, Float32Array.from(packed, x => x * scale)];
  }));
  const { symbols, encode } = createSubwordTokenizer(config);
  const embed = token => weights["embed.weight"].subarray(token * embedding, (token + 1) * embedding);

  function step(layer, token, state) {
    const x = affine(weights[layer + ".weight_ih_l0"], embed(token), weights[layer + ".bias_ih_l0"]);
    const h = affine(weights[layer + ".weight_hh_l0"], state, weights[layer + ".bias_hh_l0"]);
    return state.map((value, i) => {
      const reset = sigmoid(x[i] + h[i]);
      const update = sigmoid(x[hidden + i] + h[hidden + i]);
      const candidate = Math.tanh(x[2 * hidden + i] + reset * h[2 * hidden + i]);
      return (1 - update) * candidate + update * value;
    });
  }

  function features(query, encoded) {
    const scores = encoded.map(state => {
      let product = 0;
      for (let i = 0; i < hidden; i++) product += state[i] * query[i];
      return product / Math.sqrt(hidden);
    });
    const max = Math.max(...scores);
    const mass = scores.map(x => Math.exp(x - max));
    const total = mass.reduce((sum, x) => sum + x, 0);
    const input = new Float32Array(2 * hidden);
    input.set(query);
    for (const [position, state] of encoded.entries()) {
      for (let i = 0; i < hidden; i++) input[hidden + i] += state[i] * mass[position] / total;
    }
    return input;
  }

  function predict(source, target, maxSteps = MAX_DECODING_STEPS) {
    if (!Number.isInteger(maxSteps) || maxSteps < 1 || maxSteps > MAX_DECODING_STEPS) {
      throw new Error("Enter a token limit between 1 and " + MAX_DECODING_STEPS + ".");
    }
    if (!Object.hasOwn(TARGET, target)) throw new Error("Choose English or Khmer as the target.");
    const clean = source.normalize("NFC").replaceAll("\u200b", "").trim().replace(/\s+/gu, " ");
    const chars = Array.from(clean);
    if (!chars.length || chars.length > 140) throw new Error("Enter 1–140 characters.");
    const tokens = encode(chars);
    const unknown = tokens.filter(token => token === UNKNOWN).length;

    let state = new Float32Array(hidden);
    const encoded = [];
    for (const token of [TARGET[target], ...tokens, END]) {
      state = step("encoder", token, state);
      encoded.push(state);
    }

    let token = START;
    let text = "";
    for (let t = 0; t < maxSteps; t++) {
      state = step("decoder", token, state);
      const logits = affine(weights["head.weight"], features(state, encoded), weights["head.bias"]);
      token = allowed[target].reduce((best, id) => logits[id] > logits[best] ? id : best);
      if (token === END) return { text: text.trim(), unknown, ended: true };
      text += symbols[token];
    }
    return { text: text.trim(), unknown, ended: false };
  }

  return { predict };
}
