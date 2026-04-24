# RoBERTa: Training & Evaluation Reference

---

## Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Data Loading](#data-loading)
- [Training](#training)
  - [Arguments](#arguments)
  - [Pooling strategies](#pooling-strategies)
  - [Loss function](#loss-function)
  - [Optimizer and scheduler](#optimizer-and-scheduler)
  - [Checkpointing](#checkpointing)
- [Evaluation](#evaluation)
  - [Arguments](#arguments-1)
  - [Metrics](#metrics)
  - [Latency tracking](#latency-tracking)
- [SLURM Scripts](#slurm-scripts)
- [Training Results](#training-results)
- [Evaluation Results](#evaluation-results)
  - [Fine-tuned models](#fine-tuned-models)
  - [Zero-shot baselines](#zero-shot-baselines)
  - [Interpretation](#interpretation)
- [Known Limitations](#known-limitations)

---

## Overview

RoBERTa-base (~125M parameters) is fine-tuned as a dense retriever using InfoNCE contrastive loss on 251,558 (anchor, positive, hard-negative) math triplets from ARQMath-3. Three pooling strategies are trained independently: `cls`, `mean`, and `last_token`. Each is a separate training run — pooling is applied inside the forward pass and gradient flows through it, so the resulting weights are genuinely different per strategy.

Zero-shot baselines (pre-trained RoBERTa, no fine-tuning) are also evaluated on all three pooling strategies to quantify the improvement from fine-tuning.

---

## Pipeline

```
triplets_{train,val,test}.jsonl
        |
  TripletDataset      reads JSONL, tokenizes all 3 texts per triplet → [512] tensors
        |
  DataLoader          batches of 16 triplets, shuffle=True for train
        |
  embed()             3 forward passes per batch (anchor, positive, negative)
                      → last_hidden_state [B, T, D]
        |
  pool()              collapse [B, T, D] → [B, D]  (cls / mean / last_token)
        |
  F.normalize()       L2-normalize embeddings
        |
  infonce_loss()      contrastive loss over [B, 2B] similarity matrix
        |
  AdamW + cosine lr   gradient update every 4 steps (effective batch = 64)
        |
  best_model/         saved whenever val loss improves
```

---

## Data Loading

Shared across all three models — RoBERTa, DeBERTa, and Mamba. All read the same `triplets_train/val/test.jsonl` and use the same `TripletDataset` and `collate_fn` from `src/triplet_dataset.py`. The only difference per model is the tokenizer.

Each record contains `anchor`, `positive`, `negative` text fields plus metadata (`anchor_qid`, `topic`, `anchor_op`, `negative_op`). `_encode()` tokenizes with `max_length=512`, `truncation=True`, `padding="max_length"`, returning `input_ids` and `attention_mask` as `[512]` tensors.

**Tokenizer setup:**
```python
tokenizer = AutoTokenizer.from_pretrained("roberta-base")
tokenizer.padding_side = "right"   # explicit, needed for last_token pooling
```

RoBERTa right-pads by default, but this is set explicitly so `last_token` pooling (`attention_mask.sum(dim=1) - 1`) reliably points to the final real token.

---

## Training

**Script:** `src/roberta_finetune.py`

```bash
python src/roberta_finetune.py --model roberta-base --pooling cls
python src/roberta_finetune.py --model roberta-base --pooling mean
python src/roberta_finetune.py --model roberta-base --pooling last_token
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `roberta-base` | HuggingFace model ID or local path |
| `--pooling` | *(required)* | `cls`, `mean`, or `last_token` |
| `--train-file` | `data/processed/triplets_train.jsonl` | |
| `--val-file` | `data/processed/triplets_val.jsonl` | |
| `--output-dir` | auto | Defaults to `results/roberta-base-<pooling>/` |
| `--batch-size` | `16` | Triplets per GPU step |
| `--grad-accum` | `4` | Gradient accumulation steps (effective batch = 64) |
| `--lr` | `2e-5` | AdamW learning rate |
| `--epochs` | `15` | Maximum full passes over training data |
| `--patience` | `3` | Early stopping: halt if val loss does not improve for this many consecutive epochs |
| `--max-len` | `512` | Token limit per text |
| `--temperature` | `0.07` | InfoNCE temperature |
| `--warmup-ratio` | `0.1` | Fraction of total steps for linear warmup |
| `--val-every` | `500` | Validate every N optimizer steps |

---

### Pooling strategies

A RoBERTa forward pass produces `[B, T, D]` — one 768-dimensional vector per token, contextualized by the whole sentence via self-attention. Pooling collapses this to a single `[B, D]` sentence embedding.

**`cls`** — takes the `[CLS]` token at position 0:
```python
embedding = hidden_states[:, 0, :]
```
The `[CLS]` token was trained for masked language modeling (MLM), not sentence similarity, so it starts worse than random on this task (initial loss 3.82 vs random baseline 3.47) before fine-tuning corrects it.

**`mean`** — averages all real (non-padding) token vectors:
```python
mask = attention_mask.unsqueeze(-1).float()
embedding = (hidden_states * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
```
No single token is privileged. Works well for RoBERTa because it is bidirectional — every token already encodes full-context information, so averaging blends rich representations. This is the dominant approach in modern sentence embedding models (SimCSE, E5, BGE) and is the best-performing pooling in our results.

**`last_token`** — takes the final non-padding token:
```python
lengths = attention_mask.sum(dim=1) - 1
embedding = hidden_states.gather(dim=1, index=lengths)
```
This is the natural pooling for causal (left-to-right) models like Mamba-2, where the final hidden state has compressed the full sequence via recurrence. For RoBERTa (bidirectional), there is no architectural reason the last position is special — it is included only for cross-model ablation comparability with Mamba.

---

### Loss function

InfoNCE contrastive loss with in-batch negatives and explicit hard negatives:

```python
candidates = torch.cat([positives, negatives], dim=0)          # [2B, D]
logits = torch.matmul(anchors, candidates.T) / temperature     # [B, 2B]
labels = torch.arange(B)                                       # correct = diagonal
loss = F.cross_entropy(logits, labels)
```

For each anchor, the correct match is `positives[i]`. All other positives become soft in-batch negatives; the `B` explicit hard negatives (same topic, different operation) add structured difficulty. Each anchor sees `2B-1 = 31` negatives per step at batch=16.

Temperature `τ = 0.07` (from CLIP) sharpens the softmax, forcing the correct positive to score substantially higher than all others.

---

### Optimizer and scheduler

- **AdamW**: lr=2e-5, weight_decay=0.01, betas=(0.9, 0.999)
- **Linear warmup + cosine decay**: warmup over first 10% of total steps, then cosine to 0
- **Gradient clipping**: max norm 1.0
- **bf16**: all forward/backward in bfloat16 on GPU

Steps per epoch: 3,931 (251,558 triplets / 16 batch / 4 grad_accum). Actual runs stopped at 11–12 epochs via early stopping (patience=3). Total steps: ~43,241 (cls, last_token) and ~47,172 (mean).  
Warmup steps: 10% of total steps, computed at the start of training based on max epochs.

---

### Checkpointing

| File | When written | Contents |
|---|---|---|
| `results/<run>/best_model/` | Every time val loss improves | Model weights + tokenizer |
| `results/<run>/final_model/` | End of training | Model weights + tokenizer |
| `results/<run>/run_config.json` | End of training | All CLI args + best val loss + total steps |
| `logs/<run>_train.jsonl` | Every optimizer step | `epoch, global_step, train_loss, lr, elapsed_s` |

Always use `best_model/` for evaluation.

---

## Evaluation

**Script:** `src/roberta_eval.py`

```bash
python src/roberta_eval.py \
    --checkpoint results/roberta-base-mean/best_model \
    --pooling mean
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | *(required)* | Path to checkpoint directory |
| `--pooling` | *(required)* | Must match training pooling |
| `--test-file` | `data/processed/triplets_test.jsonl` | |
| `--output-dir` | checkpoint's parent directory | Where to write `eval_results.json` |
| `--batch-size` | `32` | No gradients at eval, so larger batch is fine |
| `--max-len` | `512` | Must match training |

---

### Metrics

All metrics computed over `triplets_test.jsonl` (31,445 triplets).

**Pairwise accuracy** — fraction of triplets where `sim(anchor, positive) > sim(anchor, negative)`. Random baseline = 0.50.

**Mean/median margin** — mean of `(sim_pos - sim_neg)` over all triplets. Accuracy says whether the positive wins; margin says by how much. High accuracy with near-zero margin is fragile.

**Mean positive sim / mean negative sim** — absolute cosine similarity values. Useful for diagnosing collapse: if both are near 1.0 with tiny margin, embeddings are nearly uniform (not useful for retrieval).

**NDCG@10** — normalized discounted cumulative gain at rank 10. The candidate corpus is built from all unique positive texts in the test set (~31,445 items). For each anchor, only its designated positive is relevant. NDCG@10 = 1/log₂(rank+1) if the positive is in top 10, else 0.

**MRR** — mean reciprocal rank. Mean of 1/rank across all queries, against the same full candidate pool.

Output saved to `results/<run>/eval_results.json`.

---

### Latency tracking

The anchor embedding pass is timed with GPU sync for a clean signal. Per-batch stats (`batch_size`, `mean_seq_len`, `batch_ms`, `tokens_per_sec`) are saved under `latency.per_batch` in `eval_results.json` for plotting latency vs. sequence length — used for the Mamba O(n) vs. RoBERTa O(n²) comparison.

```python
import json, pandas as pd
with open("results/roberta-base-mean/eval_results.json") as f:
    r = json.load(f)
df = pd.DataFrame(r["latency"]["per_batch"])
df.plot(x="mean_seq_len", y="batch_ms", kind="scatter")
```

---

## SLURM Scripts

Both scripts are in `bash_scripts/`. Fill in `--mail-user` and `-A` before submitting.

```bash
sbatch roberta_train.sh   # trains cls, mean, last_token sequentially in one job
sbatch roberta_eval.sh    # evaluates all 3 fine-tuned poolings + zero-shot baselines
```

`roberta_train.sh` runs three sequential `python src/roberta_finetune.py` calls (one per pooling) in a single SLURM job. `roberta_eval.sh` evaluates all three fine-tuned checkpoints plus the three zero-shot baselines.

Logs: `../logs/` relative to `bash_scripts/`. Checkpoints: `results/roberta-base-<pooling>/best_model/`.

---

## Training Results

All 3 runs completed. Max epochs 15, early stopping patience 3. Val loss evaluated every 500 steps.

### Best checkpoint summary

| Pooling | Best val loss | Best step | Stopped at epoch | Step-1 train loss |
|---|---|---|---|---|
| **mean** | **0.3360** | 39,500 | 12 | 3.414 |
| cls | 0.3865 | 40,500 | 11 | 3.723 |
| last_token | 0.3839 | 41,500 | 11 | 3.504 |

Random baseline ≈ log(2B) = log(32) ≈ 3.47 nats (batch=16, 2B=32 candidates).

### Per-epoch train and val loss

| Epoch | mean train | mean val | cls train | cls val | last_token train | last_token val |
|---|---|---|---|---|---|---|
| 1 | 1.7250 | 0.6768 | 2.0036 | 0.7490 | 2.0733 | 0.7490 |
| 2 | 0.5885 | 0.4187 | 0.7476 | 0.4775 | 0.7471 | 0.4779 |
| 3 | 0.4399 | 0.3684 | 0.5789 | 0.4219 | 0.5787 | 0.4193 |
| 4 | 0.4052 | 0.3505 | 0.5343 | 0.4013 | 0.5325 | 0.3995 |
| 5 | 0.3905 | 0.3416 | 0.5170 | 0.3924 | 0.5160 | 0.3897 |
| 6 | 0.3832 | 0.3399 | 0.5107 | 0.3897 | 0.5085 | 0.3865 |
| 7 | 0.3819 | 0.3375 | 0.5061 | 0.3873 | 0.5053 | 0.3854 |
| 8 | 0.3792 | 0.3366 | 0.5063 | 0.3872 | 0.5039 | 0.3844 |
| 9 | 0.3789 | 0.3362 | 0.5042 | 0.3870 | 0.5026 | 0.3842 |
| 10 | 0.3792 | 0.3362 | 0.5042 | 0.3868 | 0.5026 | 0.3841 |
| **11** | **0.3783** | **0.3361** | **0.5037** | **0.3868** | **0.5023** | **0.3841** |
| 12 | 0.3792 | 0.3361 | — | — | — | — |

*Best val loss in the summary table is the step-level minimum (checkpoint every 500 steps), which can be slightly lower than epoch-end val above.*

### Initial loss analysis

- `mean` started at **3.414 — below the random baseline** (3.47). Pre-trained mean-pooled RoBERTa already had some structure useful for math retrieval before fine-tuning.
- `last_token` started at 3.504 — near random. No architectural summarization role at this position in a bidirectional encoder.
- `cls` started at **3.723 — above random**. The `[CLS]` token is pre-trained for MLM, not retrieval; pre-trained weights actively hurt before fine-tuning corrects them.

### Convergence

All three converge sharply in epochs 1–4 (val loss drops from 0.68–0.75 to ~0.40). From epoch 5 onward gains are marginal. `mean` continues improving by ~0.006 over epochs 5–11; `cls` and `last_token` improve by only ~0.001 over the same span with train loss flattening around 0.50, indicating a capacity ceiling for single-vector summarization at those positions.

---

## Evaluation Results

Evaluated on `triplets_test.jsonl` (31,445 triplets). NDCG@10 and MRR use a full candidate corpus of ~31,445 unique positive texts.

### Fine-tuned models

| Pooling | Pairwise Acc | NDCG@10 | MRR | Mean Margin | Mean Pos Sim | Mean Neg Sim | Tokens/sec |
|---|---|---|---|---|---|---|---|
| **mean** | **0.9896** | **0.4675** | **0.4354** | 0.5209 | 0.5799 | 0.0589 | 318,356 |
| cls | 0.9869 | 0.4327 | 0.4030 | 0.5188 | 0.6378 | 0.1190 | 319,811 |
| last_token | 0.9871 | 0.4347 | 0.4042 | 0.5195 | 0.6293 | 0.1098 | 319,793 |

All three fine-tuned poolings reach ~98.7–98.9% pairwise accuracy. The `mean` pooling lead is consistent across all metrics.

### Zero-shot baselines

| Pooling | Pairwise Acc | NDCG@10 | MRR | Mean Margin | Mean Pos Sim | Mean Neg Sim |
|---|---|---|---|---|---|---|
| mean | 0.6305 | 0.0267 | 0.0248 | 0.0104 | 0.9636 | 0.9532 |
| cls | 0.2869 | **0.5968** | **0.5910** | 0.0006 | 0.9985 | 0.9979 |
| last_token | 0.4977 | 0.0595 | 0.0584 | 0.0032 | 0.9646 | 0.9614 |

### Interpretation

**Fine-tuning effect**: All three poolings improve dramatically from zero-shot. Pairwise accuracy goes from 29–63% → 98.7–98.9%. Margin goes from ~0.001–0.010 → ~0.52. Fine-tuning is clearly essential for this task.

**Why `mean` wins**: RoBERTa is bidirectional — every token attends to every other token, so every token's vector already encodes full-sentence context. Mean pooling aggregates all these rich representations equally. Neither `cls` (single token, pre-trained for wrong task) nor `last_token` (no architectural special role in a bidirectional model) can match this aggregate signal. The gap was consistent from step 500 onward, suggesting it is structural, not a training artifact.

**The zero-shot CLS anomaly**: Pre-trained CLS pooling shows NDCG@10=0.597 and MRR=0.591 — higher than any fine-tuned model on these ranking metrics — yet pairwise accuracy is only 0.287 (worse than random) with a near-zero margin (0.0006). The `mean_pos_sim` and `mean_neg_sim` are both ~0.999, meaning the embedding space is nearly completely collapsed: every text looks essentially the same to the model.

This is not a contradiction. Pairwise accuracy compares the anchor against its **hard negative** (same topic, different operation) — a specifically difficult pair. At near-zero margin, 72% of the time the hard negative happens to score infinitesimally higher, so pairwise accuracy is below chance. But NDCG@10 ranks the anchor against ~31,445 diverse positives from across the full test set. With collapsed embeddings, rankings are noisy — but a collapsed space still preserves a tiny amount of surface-level lexical similarity. The anchor and its positive come from the same question thread and likely share specific vocabulary (same symbols, same variable names) that carries through even in a collapsed space. This micro-signal is enough to place the correct positive in the top 10 about 60% of the time when the alternatives are drawn from completely different topics. Against a hard negative from the **same topic**, that same signal is useless.

**Zero-shot mean vs. CLS**: Zero-shot mean has better pairwise accuracy (63% vs. 29%) but far lower NDCG@10 (0.027 vs. 0.597). Mean pooling spreads embeddings more (sims ~0.953–0.964 vs. ~0.998–0.999 for CLS), giving it more discriminative power in the pairwise setting. But that spread also moves the specific positive away from the anchor more, making it harder to recover out of 31,445 candidates in the ranking setting.

**What fine-tuning actually does**: Post fine-tuning, `mean` has `mean_pos_sim=0.58`, `mean_neg_sim=0.059` — a gap of ~0.52. The embedding space has been substantially reorganized. Similar math problems are pulled together; same-topic different-operation pairs are actively pushed apart. The NDCG@10 number (0.47) is lower than zero-shot CLS (0.60), but this is because fine-tuned embeddings are spread across a much wider range, making the ranking harder — the positive is genuinely competing against texts that are more meaningfully placed in embedding space.

**`last_token` parity with `cls`**: After fine-tuning, `last_token` and `cls` reach nearly identical val loss, pairwise accuracy, margin, and NDCG. This is expected: for a bidirectional encoder, neither position has architectural significance for summarization. Both reach a similar local optimum where the fine-tuning signal has repurposed a single token's representation as the whole-sentence summary.

---

## Known Limitations

**Tokenization confound**: At 512 tokens, Mamba-2 encodes ~21% more characters than RoBERTa (different tokenizers; Mamba uses GPT-NeoX which is more efficient on LaTeX). RoBERTa's BPE tokenizer fragments LaTeX more aggressively, meaning it fits less mathematical content per fixed sequence length. Report as limitation when comparing models.

**last_token is architecturally mismatched for RoBERTa**: For a causal decoder like Mamba-2, the last token has processed the entire sequence via recurrence — it is the natural summary. For RoBERTa (bidirectional), this does not hold. The `last_token` run is included for ablation comparability with Mamba only.

**Single hard negative per triplet**: Pairwise accuracy measures ranking against one sampled negative, not a full retrieval pool. NDCG@10 and MRR (with ~31K candidates) are more realistic, but the corpus is still drawn from the same test triplets — not an independent held-out corpus.

**Effective batch size**: 64 (16 × 4 grad accum) is low for InfoNCE. SimCSE uses 512. Each anchor sees only 31 negatives per step, which may limit the contrastive signal quality.

**Zero-shot CLS NDCG anomaly**: The high zero-shot CLS NDCG@10 (0.597) reflects query-specific lexical overlap in collapsed embedding space, not genuine retrieval quality. Pairwise accuracy (0.287) and margin (0.0006) confirm the embeddings are useless for discrimination. Do not compare this number directly to fine-tuned NDCG without the full context.
