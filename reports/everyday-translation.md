# Everyday Khmer–English translation experiment

The [online demo](https://unbu-man.github.io/KhmerMind-Khmer-Language-Intelligence-Engine/translation.html) runs a compact bidirectional GRU encoder–decoder with dot-product attention. It starts from random weights. The browser uses the exported model and requires no inference API. The [character training lab](https://unbu-man.github.io/KhmerMind-Khmer-Language-Intelligence-Engine/translation-lab.html) remains available for adjusting and training the original model in a browser.

## Data

The November 28, 2026 snapshot of [Tatoeba exports](https://downloads.tatoeba.org/exports/per_language/) yielded 934 English–Khmer pairs after filtering missing credits, script mismatches, very long inputs, and duplicate sentences. Tatoeba sentences are credited to their original contributors under [CC BY 2.0 France](https://creativecommons.org/licenses/by/2.0/fr/). The example credits link to the original sentences. Preparation normalizes Unicode and whitespace and removes zero-width spaces. See [Tatoeba's attribution guidance](https://en.wiki.tatoeba.org/articles/show/using-the-tatoeba-corpus).

| Split | Pairs | Used for |
| --- | ---: | --- |
| Train | 835 | Learn the shared subword vocabulary and train weights |
| Validation | 52 | Select the checkpoint by target-token cross-entropy |
| Test | 47 | Compare final model with the previous demo |

Pairs sharing an English or Khmer sentence after case, punctuation and whitespace normalization are excluded before the split. This blocks exact overlap. Related phrasings can still appear across splits.

## Results

Both models translated the same test set, which contained no exact sentence overlap with the original demo's corpus. Predictions were generated using the browser inference code and the deployed 8-bit weights.

| Direction | Mean character error, previous | Mean character error, new | Exact matches, previous → new |
| --- | ---: | ---: | ---: |
| English → Khmer | 157.8% | 115.4% | 0/47 → 0/47 |
| Khmer → English | 157.8% | 86.9% | 0/47 → 0/47 |

Mean character error averages the number of character insertions, deletions and substitutions per reference character for each sentence. Insertions can push the result above 100%. The gain measures resemblance to one reference, and the outputs still frequently lose names, key details, or whole meanings. For example, for “Please wait a moment” ([witbrock](https://tatoeba.org/en/sentences/show/430067)), the Khmer reference is “សូមចាំបន្តិច ។” ([angkorsovannnaga](https://tatoeba.org/en/sentences/show/3742148)), and the model produced “សូមមែនធ្លាក់ច្រើន។” The demo exposes held-out examples so readers can see these errors. This remains a research baseline for short inputs.

## Reproduce

From the root of the repository. Training was run with Python 3.12, PyTorch 2.7.1 CPU, and seed 37. The best validation loss was 3.079 nats per target token at epoch 17. Training stopped at epoch 25.

```sh
mkdir -p /tmp/khmermind-data /tmp/khmermind-model
base=https://downloads.tatoeba.org/exports/per_language
curl -fL "$base/khm/khm-eng_links.tsv.bz2" -o /tmp/khmermind-data/khm-eng_links.tsv.bz2
curl -fL "$base/khm/khm_sentences_detailed.tsv.bz2" -o /tmp/khmermind-data/khm_sentences_detailed.tsv.bz2
curl -fL "$base/eng/eng_sentences_detailed.tsv.bz2" -o /tmp/khmermind-data/eng_sentences_detailed.tsv.bz2
python -m pip install torch==2.7.1
python scripts/prepare_everyday_translation.py /tmp/khmermind-data /tmp/khmermind-data/pairs.jsonl
python scripts/train_everyday_translation.py /tmp/khmermind-data/pairs.jsonl /tmp/khmermind-model
node scripts/evaluate_everyday_translation.mjs /tmp/khmermind-data/pairs.jsonl /tmp/khmermind-model /tmp/khmermind-model/results.json
```

Tatoeba exports change over time. Exact dataset provenance uses these SHA-256 values for the original archives.

| Archive | SHA-256 |
| --- | --- |
| `eng_sentences_detailed.tsv.bz2` | `a81306a6c9b2c69735604f55b1118a4eb578d6c08f3e8863eb00332235bd6f33` |
| `khm-eng_links.tsv.bz2` | `81e05aca44cb40b5b65f272d781ffa65433f00521e9a9650fc6b152816f9c029` |
| `khm_sentences_detailed.tsv.bz2` | `d7a08282ce56f5ba246dd000b39af912aa95b9479710ab9493c58411358e4de1` |
