"""Train a CPU-friendly bidirectional Khmer–English model from random weights."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import struct

import torch
from torch import nn

PAD, START, END, UNKNOWN, KHMER, ENGLISH = range(6)
LANGUAGES = {"km": KHMER, "en": ENGLISH}


def merge(tokens, pair, token):
    result = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            result.append(token)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


class Tokenizer:
    def __init__(self, alphabet, merges):
        self.alphabet = alphabet
        self.merges = merges
        self.ids = {char: i + 6 for i, char in enumerate(alphabet)}
        self.symbols = [""] * 6 + alphabet
        for left, right in merges:
            self.symbols.append(self.symbols[left] + self.symbols[right])

    def encode(self, text):
        tokens = [self.ids.get(c, UNKNOWN) for c in text]
        for token, pair in enumerate(self.merges, len(self.alphabet) + 6):
            tokens = merge(tokens, pair, token)
        return tokens

    @classmethod
    def learn(cls, rows, merges=256):
        text = [row[language] for row in rows for language in LANGUAGES]
        alphabet = sorted(set("".join(text)))
        ids = {char: i + 6 for i, char in enumerate(alphabet)}
        corpus = [[ids[c] for c in sentence] for sentence in text]
        pairs = []
        for token in range(len(alphabet) + 6, len(alphabet) + 6 + merges):
            counts = Counter(pair for sentence in corpus for pair in zip(sentence, sentence[1:]))
            if not counts:
                break
            pair, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if count < 3:
                break
            pairs.append(pair)
            corpus = [merge(sentence, pair, token) for sentence in corpus]
        return cls(alphabet, pairs)


class Translator(nn.Module):
    def __init__(self, vocabulary, embed=48, hidden=80):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, embed, padding_idx=PAD)
        self.encoder = nn.GRU(embed, hidden, batch_first=True)
        self.decoder = nn.GRU(embed, hidden, batch_first=True)
        self.head = nn.Linear(hidden * 2, vocabulary)
        self.dropout = nn.Dropout(0.15)

    def encode(self, source):
        states, _ = self.encoder(self.dropout(self.embed(source)))
        last = (source != PAD).sum(1) - 1
        initial = states[torch.arange(source.size(0)), last]
        return states, initial.unsqueeze(0)

    def decode(self, tokens, state, encoded, mask):
        output, state = self.decoder(self.dropout(self.embed(tokens)), state)
        scores = output @ encoded.transpose(1, 2) / math.sqrt(encoded.size(-1))
        context = scores.masked_fill(mask[:, None, :], -torch.inf).softmax(-1) @ encoded
        return self.head(torch.cat((output, context), dim=-1)), state

    def forward(self, source, target):
        encoded, initial = self.encode(source)
        return self.decode(target, initial, encoded, source == PAD)[0]


def examples(rows, tokenizer):
    return [
        (lang, [language, *tokenizer.encode(row["en" if lang == "km" else "km"]), END],
         [START, *tokenizer.encode(row[lang]), END], row[lang])
        for row in rows for lang, language in LANGUAGES.items()
    ]


def pad(sequences):
    return nn.utils.rnn.pad_sequence([torch.tensor(tokens) for tokens in sequences], batch_first=True)


def epoch(model, rows, batch_size, optimizer=None):
    total = n = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        source, target = pad([r[1] for r in batch]), pad([r[2] for r in batch])
        logits = model(source, target[:, :-1])
        labels = target[:, 1:]
        count = int(labels.ne(PAD).sum())
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=PAD)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total += float(loss.detach()) * count
        n += count
    return total / n


def export_model(model, tokenizer, allowed, output):
    tensors = {}
    with (output / "everyday-weights.bin").open("wb") as file:
        for name, tensor in model.state_dict().items():
            scale = tensor.abs().max().item() / 127 or 1.0
            data = (tensor.flatten() / scale).round().clamp(-127, 127).to(torch.int8).tolist()
            tensors[name] = {"offset": file.tell(), "size": len(data), "scale": scale}
            file.write(struct.pack(f"{len(data)}b", *data))
    config = {
        "alphabet": tokenizer.alphabet, "merges": tokenizer.merges, "allowed": allowed,
        "embedding": model.embed.embedding_dim, "hidden": model.encoder.hidden_size,
        "tensors": tensors,
    }
    (output / "everyday-model.json").write_text(json.dumps(config, ensure_ascii=False) + "\n", encoding="utf-8")


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in args.corpus.read_text(encoding="utf-8").splitlines()]
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    tokenizer = Tokenizer.learn(train)
    training, validation = examples(train, tokenizer), examples(validation, tokenizer)
    allowed = {lang: sorted({END} | {token for code, _, target, _ in training if code == lang
                                    for token in target if token >= 6}) for lang in LANGUAGES}
    model = Translator(len(tokenizer.symbols))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = float("inf")
    best_epoch = 0
    args.output.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.epochs + 1):
        rng.shuffle(training)
        model.train()
        train_loss = epoch(model, training, 48, optimizer)
        model.eval()
        with torch.no_grad():
            validation_loss = epoch(model, validation, 48)
        if validation_loss < best:
            best = validation_loss
            best_epoch = step
            export_model(model, tokenizer, allowed, args.output)
        print(f"{step:02d} train={train_loss:.3f} validation={validation_loss:.3f} best={best_epoch}", flush=True)
        if step - best_epoch >= 8:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
