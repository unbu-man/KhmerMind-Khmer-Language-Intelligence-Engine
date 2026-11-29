# Lesson 08. Train a Khmer next-token model

This demo trains a count-based language model on Khmer sentences and prints its predictions. Run it from the KhmerMind repository root with Python 3.11 or newer. It uses the standard library.

## Run the comparison on GitHub

Open the [Khmer training demo workflow](https://github.com/unbu-man/KhmerMind-Khmer-Language-Intelligence-Engine/actions/workflows/khmer-training-demo.yml), choose **Run workflow**, and leave the branch on `main`. Set the orders, smoothing, prompt, and generation length. Open the completed run and read its **Summary**. The same output appears in the **Train and compare predictions** step log.

## Command-line equivalent

```bash
python3 -m khmer_learning.train_demo --compare 1 2 3 4 --prompt 'ហាង ត្រូវ'
```

The prompt means roughly “the store must.” Spaces mark manually chosen token boundaries for this exercise. For each value of `n`, the program shows which context it used, the most likely next tokens with their training counts, a generated continuation, and validation perplexity.

| Order | Context for this prompt | Top next token | Probability | Validation perplexity |
| --- | --- | --- | ---: | ---: |
| 1 | No context | `<end>` | 10.90% | 35.16 |
| 2 | «ត្រូវ» | «ពិនិត្យ» (check) | 28.40% | 8.49 |
| 3 | «ហាង ត្រូវ» | «រាប់» (count) | 28.18% | 10.33 |
| 4 | `<start>` then «ហាង ត្រូវ» | «រាប់» (count) | 28.18% | 10.47 |

These results use `alpha=0.1`. At order 3, the greedy continuation is «រាប់ ស្តុក មុន ចុង ខែ ។», roughly “count inventory before the end of the month.” Order 4 starts with the same token and continues «រាប់ ស្តុក មុន បញ្ចប់ វេន ។», roughly “count stock before the shift ends.” At order 1, `<end>` ties with the period for the highest count. The deterministic tie rule places `<end>` first, so it stops immediately.

**How to read the result.** A trigram can condition on both words in this prompt, so it picks a different next token from the bigram. On the full validation set, the bigram gives higher probabilities to the observed tokens on average. With this small corpus, many longer contexts have few examples.

## Change one setting at a time

| Flag | What changes |
| --- | --- |
| `--n 3` | Train one model. An order-$n$ model uses up to $n-1$ preceding tokens. If the full context was unseen, it tries progressively shorter suffixes. |
| `--alpha 1.0` | Add more smoothing. It flattens the probabilities and can change perplexity. With a fixed context, equal additive smoothing preserves the count-based ranking. |
| `--prompt 'ឃ្លាំង ត្រូវ'` | Ask for a continuation after “the warehouse must.” |
| `--steps 8` | Generate at most eight new tokens. Generation stops at `<end>`. |
| `--top-k 5` | Display five candidate next tokens. The generation rule still takes the highest-ranked token at each step. |
| `--split test` | Evaluate the fixed settings on the separate test split after choosing them on validation. |

```bash
python3 -m khmer_learning.train_demo --n 3 --alpha 1.0 --prompt 'ហាង ត្រូវ'
python3 -m khmer_learning.train_demo --compare 2 3 --prompt 'ឃ្លាំង ត្រូវ' --steps 8
```

For the first command, the probability of «រាប់» falls from **28.18%** to **6.15%**. It stays the top prediction because it still has the highest count. With the default smoothing, the trigram predicts «រៀបចំ» (“arrange”) after «ឃ្លាំង ត្រូវ».

## Reproduce the math by hand

Let $C(h,w)$ be the training count of token $w$ after the context $h$. Let $C(h)$ be the sum of counts of all next tokens after $h$, and $V$ be the size of the train-only output vocabulary. The model uses additive smoothing:

$$
P(w\mid h)=\frac{C(h,w)+\alpha}{C(h)+\alpha V}.
$$

The context «ហាង ត្រូវ» appears five times in training. It leads to «រាប់» three times and «កត់ត្រា» twice. The vocabulary has 60 output tokens, including `<end>` and `<unk>`. Therefore,

$$
P(\text{រាប់}\mid \text{ហាង ត្រូវ})=
\begin{cases}
(3+0.1)/(5+0.1\cdot60)=0.2818 & \alpha=0.1,\\
(3+1)/(5+1\cdot60)=0.0615 & \alpha=1.
\end{cases}
$$

For the evaluation split, the mean loss and perplexity are

$$
L=-\frac{1}{T}\sum_{t=1}^{T}\log P(w_t\mid h_t),\qquad
\operatorname{PPL}=\exp(L),
$$

where $T$ is the number of predicted tokens, including sentence endings. Use lower perplexity when comparing models over the same tokenized evaluation text and vocabulary.

## What the model trains on

The [demo corpus](../data/training_demo_khmer.jsonl) contains 24 training, six validation, and six test sentences, written as a small synthetic inventory and sales exercise. Each row has an `id`, `split`, and manually space-segmented Khmer `text`. Only training rows contribute counts and vocabulary. Tokens encountered for the first time in evaluation map to `<unk>`. The loader rejects identical normalized texts across the dataset. The splits share a small domain and sentence patterns, so the numbers illustrate the experiment rather than estimate performance on general Khmer.

To test your own data, pass `--corpus path/to/your.jsonl` in the same format. The [implementation](../khmer_learning/train_demo.py) contains the training, backoff, evaluation, and greedy generation logic. This is the count-based baseline for the planned neural language model.
