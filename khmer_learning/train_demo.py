"""Train a small Khmer next-token model and compare its predictions."""
import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .tokenization import normalize_token_text

CORPUS = Path(__file__).resolve().parents[1] / "data" / "training_demo_khmer.jsonl"
BOS, EOS, UNKNOWN = "<start>", "<end>", "<unk>"
SPLITS = ("train", "validation", "test")


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(normalize_token_text(text).split())


def load_corpus(path: Path) -> dict[str, list[tuple[str, ...]]]:
    splits: dict[str, list[tuple[str, ...]]] = {split: [] for split in SPLITS}
    ids = set()
    sequences = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                identifier, split, text = row["id"], row["split"], row["text"]
                if not isinstance(identifier, str) or not identifier.strip() or identifier in ids:
                    raise ValueError("Each example needs a unique nonempty ID.")
                if split not in splits or not isinstance(text, str):
                    raise ValueError("Each example needs a valid split and text.")
                tokens = tokenize(text)
                if not tokens or any(token in (BOS, EOS, UNKNOWN) for token in tokens):
                    raise ValueError("Use nonempty text without reserved tokens.")
                if tokens in sequences:
                    raise ValueError("Duplicate normalized text.")
                ids.add(identifier)
                sequences.add(tokens)
                splits[split].append(tokens)
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not all(splits.values()):
        raise ValueError("Provide at least one sentence in each split.")
    return splits


@dataclass(frozen=True)
class NGramModel:
    order: int
    alpha: float
    vocabulary: tuple[str, ...]
    counts: dict[tuple[str, ...], Counter[str]]

    @classmethod
    def fit(cls, sentences: list[tuple[str, ...]], order: int, alpha: float) -> "NGramModel":
        if order < 1 or not sentences or not all(sentences):
            raise ValueError("Choose n >= 1 and provide nonempty training sentences.")
        vocabulary = tuple(sorted({EOS, UNKNOWN}.union(*sentences)))
        if not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(alpha * len(vocabulary)):
            raise ValueError("Use a positive finite smoothing value within floating-point range.")
        counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        for sentence in sentences:
            padded = (BOS,) * (order - 1) + sentence + (EOS,)
            for index in range(order - 1, len(padded)):
                target = padded[index]
                for width in range(order):
                    counts[padded[index - width:index]][target] += 1
        return cls(order, alpha, vocabulary, dict(counts))

    def _context(self, history: tuple[str, ...]) -> tuple[str, ...]:
        tail = history[-(self.order - 1):] if self.order > 1 else ()
        known = tuple(token if token in self.vocabulary else UNKNOWN for token in tail)
        padded = (BOS,) * (self.order - 1 - len(known)) + known
        for start in range(len(padded) + 1):
            context = padded[start:]
            if context in self.counts:
                return context
        return ()

    def predict(self, history: tuple[str, ...]) -> tuple[tuple[str, ...], list[tuple[str, float, int]]]:
        context = self._context(history)
        counts = self.counts[context]
        total = counts.total() + self.alpha * len(self.vocabulary)
        ranked = sorted(self.vocabulary, key=lambda token: (-counts[token], token))
        return context, [(token, (counts[token] + self.alpha) / total, counts[token])
                         for token in ranked]

    def evaluate(self, sentences: list[tuple[str, ...]]) -> tuple[float, int]:
        loss = 0.0
        targets = 0
        for sentence in sentences:
            for index, token in enumerate((*sentence, EOS)):
                target = token if token in self.vocabulary else UNKNOWN
                counts = self.counts[self._context(sentence[:index])]
                total = counts.total() + self.alpha * len(self.vocabulary)
                loss += math.log(total) - math.log(counts[target] + self.alpha)
                targets += 1
        return loss / targets, targets

    def complete(self, prompt: tuple[str, ...], steps: int) -> tuple[str, ...]:
        continuation: list[str] = []
        for _ in range(steps):
            _, ranked = self.predict((*prompt, *continuation))
            token = ranked[0][0]
            if token == EOS:
                break
            continuation.append(token)
        return tuple(continuation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--n", type=int, help="Train a single model (default: 3)")
    order.add_argument("--compare", type=int, nargs="+", metavar="N", help="Try multiple orders")
    parser.add_argument("--alpha", type=float, default=0.1, help="Additive smoothing (default: 0.1)")
    parser.add_argument("--prompt", default="ហាង ត្រូវ", help="Manually space-segmented Khmer")
    parser.add_argument("--steps", type=int, default=6, help="Maximum new tokens")
    parser.add_argument("--top-k", type=int, default=4, help="Number of displayed predictions")
    parser.add_argument("--split", choices=SPLITS[1:], default="validation")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    args = parser.parse_args()
    if args.steps < 0 or args.top_k < 1:
        parser.error("Use --steps >= 0 and --top-k >= 1.")
    try:
        data = load_corpus(args.corpus)
        prompt = tokenize(args.prompt)
        if any(token in (BOS, EOS, UNKNOWN) for token in prompt):
            raise ValueError("Use regular text for --prompt.")
        orders = args.compare if args.compare is not None else [3 if args.n is None else args.n]
        print(f"Corpus: {len(data['train'])} training / {len(data[args.split])} {args.split} sentences")
        print(f"Prompt: {' '.join(prompt) or '(start of sentence)'}")
        for n in orders:
            model = NGramModel.fit(data["train"], n, args.alpha)
            loss, count = model.evaluate(data[args.split])
            context, predictions = model.predict(prompt)
            continuation = model.complete(prompt, args.steps)
            try:
                perplexity = math.exp(loss)
            except OverflowError:
                perplexity = math.inf
            print(f"\nn={n}, alpha={args.alpha:g}, vocabulary={len(model.vocabulary)}")
            print(f"  Context used: {' '.join(context) or '(unigram)'}")
            print(f"  {args.split}: {count} targets, loss={loss:.3f} nats, perplexity={perplexity:.2f}")
            for token, probability, observed in predictions[:args.top_k]:
                print(f"  {token:<16} {probability:7.2%}   count={observed}")
            print(f"  Greedy continuation: {' '.join(continuation) or '(no tokens)'}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
