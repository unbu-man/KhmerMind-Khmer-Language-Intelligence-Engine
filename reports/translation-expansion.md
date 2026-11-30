# KhmerMind translation with 5,000 training pairs

The [browser comparison](https://unbu-man.github.io/KhmerMind-Khmer-Language-Intelligence-Engine/translation-expansion.html) runs both models side by side on the same input. The experiment asks whether adding short, bilingual examples helps the original GRU translate new combinations of counts, items, people, and places.

## Data and training

| Split | Tatoeba | Generated from bilingual templates | Total |
| --- | ---: | ---: | ---: |
| Train | 835 | 4,165 | 5,000 |
| Validation | 52 | 80 | 132 |
| Test | 47 | 100 | 147 |

The added pairs come from hand-authored English and Khmer templates for directions, shopping, food, and daily plans. They were generated locally and have no independent speaker review. The generator discards normalized duplicates. It reserves whole groups before sampling training rows. A group includes alternate phrasings of the same item and count, both directions between two places, or all times and polarities for a person and place. The 100 generated test pairs use unseen combinations of familiar templates, 25 per domain. The 47 Tatoeba pairs use independent human-authored wording, with the same test split as the [original GRU experiment](everyday-translation.md).

Both runs use the same model design, seed, optimizer, batch size, and validation-loss checkpoint selection. The larger run learns its subword vocabulary from the expanded training data. It also gets more optimizer updates per epoch, and its validation split includes generated examples. The comparison measures the whole data expansion procedure.

## Results

| Test set | Direction | Exact, 835 pairs | Exact, 5,000 pairs | Mean character error, 835 → 5,000 |
| --- | --- | ---: | ---: | ---: |
| Generated combinations | English → Khmer | 0/100 | 98/100 | 106.7% → 0.2% |
| Generated combinations | Khmer → English | 0/100 | 100/100 | 124.4% → 0.0% |
| Tatoeba | English → Khmer | 0/47 | 0/47 | 115.4% → 92.9% |
| Tatoeba | Khmer → English | 0/47 | 0/47 | 86.9% → 81.4% |

| Generated-case detail | English → Khmer, 835 → 5,000 | Khmer → English, 835 → 5,000 |
| --- | ---: | ---: |
| Numbers | 0/50 → 50/50 | 0/50 → 50/50 |
| Expected negation or affirmation | 44/77 → 77/77 | 42/77 → 77/77 |
| Place names | 0/50 → 50/50 | 0/50 → 50/50 |

For example, the expanded model translated “The train station is not near the bridge” as “ស្ថានីយរថភ្លើងមិននៅជិតស្ពានទេ។” One of its two generated-case misses inserted “ភ្លើង” after “សាលារៀន” in “Is the school near the restaurant?” The place-name check still passed because both names appeared. On a Tatoeba input meaning “I’m thirsty,” the expanded Khmer → English output was “I understand.” The browser comparison includes examples from both sources. Tatoeba credits for the thirst example are [CK (English)](https://tatoeba.org/en/sentences/show/1814) and [angkorsovannnaga (Khmer)](https://tatoeba.org/en/sentences/show/4568044) under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).

The best checkpoint was epoch 23 at a validation loss of 1.320 nats per token. Training stopped at epoch 31. These results support translation within the generated patterns and show that general-purpose translation remains unreliable.

## Metrics

- **Exact matches** normalize Unicode, case, punctuation, spacing, and English or Khmer digits. One reference can miss valid alternatives.
- **Character error** counts edits relative to the reference length and averages the per-sentence results. It measures differences in wording.
- **Feature checks** test whether written digits match in order, an expected negation marker is present or absent, and expected place names appear. These checks can accept an otherwise wrong translation, such as a sentence that swaps the origin and destination. The number check expects digits. A review of complete meaning and fluency needs a bilingual reviewer.

## Reproduce

Follow the [data download instructions](everyday-translation.md#reproduce) to prepare `/tmp/khmermind-data/pairs.jsonl` from the Tatoeba snapshot. The same fixed 835-pair checkpoint is bundled in `docs/`.

```sh
mkdir -p /tmp/khmermind-expansion
python scripts/prepare_translation_expansion.py /tmp/khmermind-data/pairs.jsonl /tmp/khmermind-expansion/pairs.jsonl
python scripts/train_everyday_translation.py /tmp/khmermind-expansion/pairs.jsonl /tmp/khmermind-expansion/model --epochs 45 --threads 5
node scripts/evaluate_translation_expansion.mjs /tmp/khmermind-expansion/pairs.jsonl /tmp/khmermind-expansion/model /tmp/khmermind-expansion/results.json
```

The evaluator runs the exported 8-bit weights with the browser inference code and records every prediction before aggregation.

## Browser training

The [live trainer](https://unbu-man.github.io/KhmerMind-Khmer-Language-Intelligence-Engine/translation-expansion.html#live-training) uses the same 5,000 training pairs, 132 validation pairs and 147 test pairs as the expanded dataset above. It initializes a small Transformer from random weights and reuses the training-only subword vocabulary. Each epoch trains on all 5,000 pairs in both directions, measures validation loss, and translates one validation example. The final test score uses the test split. The separately displayed GRU comparison uses its existing checkpoints.

The [compressed browser corpus](../docs/phrase-model/training-pairs.jsonl.gz) retains the Tatoeba sentence IDs and contributor names in each source row. The Tatoeba pairs come from the November 28, 2026 export and are attributed to their original contributors under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). A record’s sentence ID can be appended to `https://tatoeba.org/en/sentences/show/` to see its contributor page. Text was normalized and the generated examples were added as described above.

To regenerate the browser asset after the corpus preparation step:

```sh
python scripts/package_translation_corpus.py /tmp/khmermind-expansion/pairs.jsonl docs/phrase-model/training-pairs.jsonl.gz
```
