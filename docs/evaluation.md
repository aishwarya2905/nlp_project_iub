# Evaluation Reference — `mamba_eval.py`

---

## What it does

Loads a fine-tuned Mamba-2 checkpoint, runs it over the test triplets, and computes retrieval metrics that tell you how well the model separates correct answers (positives) from hard negatives. Also records inference latency at no extra cost.

---

## Quick start

```bash
python src/mamba_eval.py \
    --checkpoint results/mamba2-130m-mean/best_model \
    --pooling mean \
    --test-file data/processed/triplets_test.jsonl \
    --output-dir results/mamba2-130m-mean
```

**Always pass the same `--pooling` that was used during training.** The script loads the tokenizer from the checkpoint directory (saved there by the training script), so no tokenizer argument is needed.

---

## All arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint` | *(required)* | Path to a saved checkpoint directory, e.g. `results/mamba2-130m-mean/best_model` |
| `--pooling` | *(required)* | `mean` or `last_token` — must match what was used during training |
| `--test-file` | `data/processed/triplets_test.jsonl` | |
| `--output-dir` | checkpoint's parent directory | Where to write `eval_results.json` |
| `--batch-size` | `32` | Can be larger than training batch since no gradients are stored |
| `--max-len` | `512` | Must match training max-len |

---

## Retrieval metrics explained

All metrics are computed over the 28,523 triplets in `triplets_test.jsonl`. Each triplet has one anchor (question), one positive (best answer), and one hard negative (answer from the same topic but a different operation).

For each triplet the script embeds all three texts and computes cosine similarity between the anchor and each candidate. Cosine similarity ranges from -1 to 1; embeddings are L2-normalized before the comparison so dot product equals cosine similarity.

### Pairwise accuracy

```
pairwise_accuracy = fraction of triplets where sim(anchor, positive) > sim(anchor, negative)
```

The most direct measure: did the model rank the correct answer above the hard negative? A random baseline would score 0.5 (50% chance of guessing right). A well-trained model should be substantially above 0.5. This is also equivalent to Hits@1 and MRR in this binary ranking setting (one positive, one negative per anchor).

### Mean margin

```
mean_margin = mean over all triplets of (sim(anchor, positive) - sim(anchor, negative))
```

Accuracy only tells you whether the positive ranked above the negative; margin tells you *by how much*. A model with high accuracy but near-zero margin is fragile — a small perturbation could flip rankings. A model with large positive margin is more robust. Median margin is also reported because the distribution can be skewed by outliers.

### Mean positive sim / mean negative sim

```
mean_positive_sim = mean over all triplets of sim(anchor, positive)
mean_negative_sim = mean over all triplets of sim(anchor, negative)
```

These let you see whether the model is pulling positives up, pushing negatives down, or both. For example:
- High `mean_positive_sim` and high `mean_negative_sim` with small margin: model puts everything close together (underfit or collapsed embeddings).
- Low `mean_positive_sim` and low `mean_negative_sim` with large margin: model separates them but both are far from the anchor in absolute terms (unusual, worth investigating).
- Good outcome: `mean_positive_sim` substantially higher than `mean_negative_sim`.

---

## Latency tracking

Latency is measured on the anchor embedding pass only (no other work mixed in, GPU synchronized before stopping the clock). Per-batch stats are collected:

- `batch_ms`: wall-clock time to embed one batch of anchors
- `mean_seq_len`: average number of real (non-padding) tokens in the batch
- `tokens_per_sec`: throughput

These are saved in `eval_results.json` under `latency.per_batch` as a list, one entry per batch. You can use this to plot **latency vs sequence length** — which is the specific analysis the professor requested to demonstrate Mamba's speed advantage over Transformers (Mamba is O(n) in sequence length; Transformer attention is O(n²)).

Example: load and plot in Python:
```python
import json, pandas as pd
with open("results/mamba2-130m-mean/eval_results.json") as f:
    r = json.load(f)
df = pd.DataFrame(r["latency"]["per_batch"])
df.plot(x="mean_seq_len", y="batch_ms", kind="scatter")
```

---

## Output file: `eval_results.json`

```json
{
  "timestamp": "2025-...",
  "checkpoint": "results/mamba2-130m-mean/best_model",
  "pooling": "mean",
  "max_len": 512,
  "test_file": "data/processed/triplets_test.jsonl",
  "retrieval_metrics": {
    "pairwise_accuracy": 0.7832,
    "mean_positive_sim": 0.6541,
    "mean_negative_sim": 0.4203,
    "mean_margin": 0.2338,
    "median_margin": 0.2105,
    "n_triplets": 28523
  },
  "latency": {
    "mean_ms_per_token": 0.0421,
    "mean_tokens_per_sec": 23750.0,
    "median_tokens_per_sec": 24100.0,
    "seq_len_range": [12.0, 512.0],
    "n_batches": 892,
    "per_batch": [...]
  }
}
```

---

## Comparing runs

To compare all four runs side by side:

```python
import json
from pathlib import Path

runs = [
    "results/mamba2-130m-mean",
    "results/mamba2-130m-last_token",
    "results/mamba2-1.3b-mean",
    "results/mamba2-1.3b-last_token",
]

for run in runs:
    with open(f"{run}/eval_results.json") as f:
        r = json.load(f)
    m = r["retrieval_metrics"]
    print(
        f"{Path(run).name:30s}  "
        f"acc={m['pairwise_accuracy']:.4f}  "
        f"margin={m['mean_margin']:.4f}"
    )
```
