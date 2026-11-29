"""Neural input representations with a frozen first-release tokenizer."""
from collections import Counter
from dataclasses import dataclass

from .data import Question
from .text import NGRAM_WIDTHS, hashed_features, normalize, normalized_feature_vector
from .tokenization import BytePairEncoder

FEATURE_MODES = ("char", "byte", "bpe")
BPE_MERGE_LIMIT = 128


@dataclass(frozen=True)
class FeatureEncoder:
    mode: str
    dimensions: int
    tokenizer: BytePairEncoder | None = None

    @classmethod
    def fit(cls, mode: str, dimensions: int, initial_training: list[Question]) -> "FeatureEncoder":
        if mode not in FEATURE_MODES:
            raise ValueError(f"Unknown feature mode {mode!r}.")
        tokenizer = None
        if mode == "bpe":
            training_text = Counter(normalize(row.text) for row in initial_training)
            tokenizer = BytePairEncoder.train(training_text, BPE_MERGE_LIMIT)
        return cls(mode, dimensions, tokenizer)

    def _token_ids(self, question: str) -> tuple[int, ...]:
        text = normalize(question)
        return self.tokenizer.encode(text) if self.tokenizer else tuple(text.encode("utf-8"))

    def vector(self, question: str) -> list[float]:
        if self.mode == "char":
            return hashed_features(question, self.dimensions)
        token_ids = self._token_ids(question)
        counts = Counter(
            token_ids[start:start + width]
            for width in NGRAM_WIDTHS
            for start in range(len(token_ids) - width + 1)
        )
        encoded = (
            (b"".join(symbol.to_bytes(2, "little") for symbol in gram), count)
            for gram, count in counts.items()
        )
        return normalized_feature_vector(encoded, self.dimensions)

    def sequence_length(self, question: str) -> int:
        if self.mode == "char":
            return len(normalize(question))
        return len(self._token_ids(question))
