# Does BPE help KhmerMind retain facts?

We compared three representations for the same Khmer glossary questions: Unicode code points, raw UTF-8 bytes, and byte-pair tokens. BPE made input sequences shorter in both release orders. Its effect on retention depended on the model and release order.

## Experiment design

- We reused 30 synthetic Khmer glossary facts across three releases. Some questions include English business terms such as `safety stock`. The learning target is the correct fact ID.
- The byte-pair encoder fitted 128 merges on the 30 training questions in the first available release, then froze those merges. When the release order changes, so does the first available training set. No later training, validation, or test text contributes to the vocabulary.
- All representations use contiguous 2-, 3-, and 4-grams and a normalized 384-dimensional hashed count vector. The raw-byte comparison isolates the effect of adding learned merges to UTF-8 bytes. The code-point comparison is the existing KhmerMind baseline.
- The settings use the same three seeds, architectures, optimizer steps, replay budget, and rejection thresholds. No thresholds were recalibrated for a new representation. The glossary retrieval pipeline is unchanged.
- The evaluation uses the previously examined synthetic test split. These are exploratory comparisons on that split. An independent Khmer-reviewed evaluation is the next test of whether the effects generalize.

## The mathematics

Let $z=(z_1,\dots,z_T)$ be a sequence after normalization and tokenization. Take all adjacent groups of widths two through four. If $g$ is one such group, $c_g$ its frequency, and $h(g)$ its hash bucket, the input features are

$$
v_j=\sum_g c_g\,\mathbf 1[h(g)=j],
\qquad
x_j=\frac{v_j}{\sqrt{\sum_{k=1}^{384}v_k^2}}.
$$

When the vector is empty, keep it zero. For a toy example, if three grams land in bucket 1 and four land in bucket 2, the normalized components are $3/5$ and $4/5$. A shorter token sequence changes the available groups and their counts. It creates no automatic gain in a fixed-width classifier.

Define relative sequence reduction against the code-point baseline as

$$
1-\frac{\sum_i T_{i,\mathrm{BPE}}}{\sum_i T_{i,\mathrm{char}}}.
$$

For the standard release order that gives $1-1775/2260=0.2146$, or **21.5% shorter**. The figures count units before constructing n-grams.

| First training topic | Known test questions | Raw bytes | Code points | BPE tokens | Reduction vs. code points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sales, order 1 → 2 → 3 | 42 | 6,736 | 2,260 | 1,775 | 21.5% |
| Inventory, order 3 → 1 → 2 | 42 | 6,736 | 2,260 | 1,829 | 19.1% |

## Uniform replay results

All scores below average three seeds. Top accuracy uses the first-ranked answer before rejection. Known accuracy and unknown false answers reflect the actual output after rejection. Forgetting is the peak-to-current measure from [Lesson 06](../lessons/06-continual-learning.md).

| Model | Order | Input | Release-1 top (%) | Final old top (%) | Final new top (%) | Top forgetting (pp) | Final known (%) | Unknown false answers (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LINEAR | 1 → 2 → 3 | char | 35.7 | 10.7 | 38.1 | 20.2 | 0.0 | 0.0 |
| LINEAR | 1 → 2 → 3 | byte | 11.9 | 4.8 | 16.7 | 4.8 | 0.0 | 0.0 |
| LINEAR | 1 → 2 → 3 | bpe | 33.3 | 14.3 | 38.1 | 15.5 | 0.0 | 0.0 |
| LINEAR | 3 → 1 → 2 | char | 45.2 | 20.2 | 40.5 | 11.9 | 1.6 | 0.0 |
| LINEAR | 3 → 1 → 2 | byte | 9.5 | 13.1 | 11.9 | -1.2 | 0.0 | 0.0 |
| LINEAR | 3 → 1 → 2 | bpe | 38.1 | 10.7 | 31.0 | 26.2 | 0.0 | 0.0 |
| FFN | 1 → 2 → 3 | char | 33.3 | 3.6 | 38.1 | 28.6 | 14.3 | 87.5 |
| FFN | 1 → 2 → 3 | byte | 11.9 | 8.3 | 33.3 | 2.4 | 7.1 | 37.5 |
| FFN | 1 → 2 → 3 | bpe | 33.3 | 3.6 | 40.5 | 19.0 | 15.1 | 91.7 |
| FFN | 3 → 1 → 2 | char | 57.1 | 8.3 | 35.7 | 28.6 | 16.7 | 79.2 |
| FFN | 3 → 1 → 2 | byte | 9.5 | 9.5 | 21.4 | 3.6 | 1.6 | 37.5 |
| FFN | 3 → 1 → 2 | bpe | 38.1 | 8.3 | 35.7 | 25.0 | 12.7 | 58.3 |

With uniform replay and the linear classifier, BPE raised final old top accuracy from **10.7% to 14.3%** in the standard order while final new top accuracy stayed at **38.1%**. In the inventory-first order, old top accuracy fell from **20.2% to 10.7%**. Both outcomes matter. For the raw-byte model, a small forgetting number often accompanies low first-release accuracy. For the linear model under the fixed threshold, many otherwise correct ranks end in abstention. The current results support keeping code-point features as the default benchmark.

## Reproduce on a CPU

One standard-order BPE run:

```bash
OPENBLAS_NUM_THREADS=1 python3 -m khmer_learning benchmark --features bpe --model linear --split test --order 1 2 3 --output reports/generated/tokenizer-retention/linear-123-bpe.json
```

Use `char` or `byte` for comparison. Repeat with `--model ffn` and `--order 3 1 2` for the full grid. Each JSON contains the three seed runs for each learning method, per-question predictions, and the feature metadata. The metadata includes the fitted question IDs and exact merge rules for BPE. The command without `--features` still reproduces the original benchmark.

## Next build milestone

Build a tiny **Khmer next-token language model** on a new, source-tracked Khmer text corpus. Keep the arithmetic visible by measuring a count-based baseline first, then train a small causal Transformer on CPU. Use separate document splits and compare cross-entropy and perplexity on the same tokenized evaluation set. Give the Transformer a new batch of Khmer text only after the first evaluation, then compare replay with sequential updating on both earlier and new material. That extends the current fact classifier into a model that can generate Khmer text and gives us a second way to measure forgetting.
