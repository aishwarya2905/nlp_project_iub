# Structural Math Retrieval

Comparing SSMs (Mamba-2) vs. Transformers (RoBERTa, DeBERTa) as dense retrievers for mathematical content.

Core question: do SSMs encode mathematical *operation structure* better than transformer models?

Data and results: [OneDrive](https://indiana-my.sharepoint.com/:f:/g/personal/anobajaj_iu_edu/IgD8rvyoOtzJQ7sxXv_ey8qVAcfxyNMMTpBysuiK1A94Txg?e=BYm6Dg)

---

## Table of Contents

1. [Models](#models)
2. [Step 1 - Data Processing](#step-1--data-processing)
   - [1.1 Parse ARQMath](#11-parse-arqmath)
   - [1.2 Tag frequency analysis](#12-tag-frequency-analysis)
   - [1.3 Build training triplets](#13-build-training-triplets)
   - [1.4 Tokenization analysis](#14-tokenization-analysis)
   - [1.5 Build Phase 2 diagnostic sets](#15-build-phase-2-diagnostic-sets)
3. [Step 2 - Training](#step-2--training)
   - [Pooling strategies](#pooling-strategies)
   - [2.1 RoBERTa](#21-roberta)
   - [2.2 DeBERTa](#22-deberta)
   - [2.3 Mamba-2](#23-mamba-2)
4. [Step 3 - Phase 1 Evaluation: Standard Retrieval Metrics](#step-3--phase-1-evaluation-standard-retrieval-metrics)
   - [3.1 Metrics](#31-metrics)
   - [3.2 RoBERTa](#32-roberta)
   - [3.3 DeBERTa](#33-deberta)
   - [3.4 Mamba-2](#34-mamba-2)
5. [Step 4 - Phase 2: Operation Clustering](#step-4--phase-2-evaluation-operational-similarity-analysis)
6. [Step 5 - Cross-model Comparison](#step-5--cross-model-comparison)
7. [Results: RoBERTa](#results-roberta)
   - [Training results](#training-results)
   - [Evaluation results](#evaluation-results)
   - [Interpretation](#interpretation)

---

## Models

| Model | Params | Type | 
|---|---|---|
| `roberta-base` | ~125M | Transformer Encoder |
| `microsoft/deberta-v3-base` | ~184M | Transformer Encoder |
| `state-spaces/mamba2-130m` | ~130M | State Space Model|


---

## Step 1 - Data Processing

**SLURM script:** `bash_scripts/data_processing.sh`

```bash
sbatch bash_scripts/data_processing.sh
```

This single job runs all five sub-steps below in sequence.

---

### 1.1 Parse ARQMath

**Script:** `src/parse_arqmath.py`

Downloads `Posts.V1.3.xml` (~2.47M posts) from the ARQMath-3 collection and streams it through three filters:

- Score ≥ 0
- At least one LaTeX expression (detected from `<span class="math-container">`)
- Plain text length ≥ 50 characters

**Outputs:**

| File | Records |
|---|---|
| `data/raw/arqmath/arqmath_questions.parquet` | 849,781 questions |
| `data/raw/arqmath/arqmath_answers.parquet` | 1,294,372 answers |

---

### 1.2 Tag frequency analysis

**Script:** `src/inspect_data.py`

Counts every Math SE tag across all questions and writes `results/tag_counts.json` sorted by frequency. Used to decide which tags to include in the topic normalization map (`TOPIC_NORMALIZATION` in `src/constants.py`).

- 1,797 unique tags in the corpus
- 266 tags appear ≥ 1,000 times
- 230 of those are mapped to 9 topics; 36 had no clear topic fit and were excluded

**9 topics:** `calculus`, `linear_algebra`, `probability`, `statistics`, `algebra`, `number_theory`, `analysis`, `geometry_topology`, `discrete_math`

**Output:** `results/tag_counts.json`

---

### 1.3 Build training triplets

**Script:** `src/build_triplets.py`

Constructs `(anchor, positive, hard-negative)` triplets from the parsed data.

**Operation labeling:** Each question is assigned one operation label by counting regex matches on title + body + LaTeX. Seven operations: `differentiation`, `integration`, `limit`, `summation`, `matrix`, `statistics`, `probability`. Ties are broken by fixed priority: `differentiation > integration > limit > summation > matrix > statistics > probability`.

**Hard negative selection:** For each `(question, accepted-answer)` pair, the negative is drawn from a *different* question in the **same topic but different operation**. This forces the model to distinguish operation structure, not just subject area.

**Splitting:** At the question level (no question appears in two splits), stratified by `topic x operation`.

**Dataset funnel:**

| Stage | Questions |
|---|---|
| Loaded from Parquet | 849,781 |
| With operation label | 401,722 |
| After topic matching | 314,448 |
| After dropping missing/mismatched answers | 231,278 |

**Final splits:**

| Split | Triplets | File |
|---|---|---|
| Train | 251,558 | `data/processed/triplets_train.jsonl` |
| Val | 31,445 | `data/processed/triplets_val.jsonl` |
| Test | 31,445 | `data/processed/triplets_test.jsonl` |

Each JSONL record contains: `anchor`, `positive`, `negative` (text fields) and `anchor_qid`, `topic`, `anchor_op`, `negative_op` (metadata).

**Topic distribution (314,448 questions):**

| Topic | Questions |
|---|---|
| calculus | 97,848 |
| analysis | 81,143 |
| linear_algebra | 45,284 |
| probability | 43,288 |
| geometry_topology | 12,820 |
| algebra | 12,222 |
| discrete_math | 12,091 |
| number_theory | 5,250 |
| statistics | 4,502 |

**Operation distribution (314,448 questions):**

| Operation | Questions |
|---|---|
| integration | 73,325 |
| limit | 53,518 |
| matrix | 53,070 |
| summation | 47,834 |
| differentiation | 45,696 |
| probability | 38,606 |
| statistics | 2,399 |

---

### 1.4 Tokenization analysis

**Script:** `src/tokenization_check.py`

Samples 500 LaTeX expressions from the ARQMath corpus and tokenizes each with all three model tokenizers. Reports token/character ratios.

**Output:** `results/tokenization_check.json`

| Tokenizer | Mean tokens/char | vs. RoBERTa |
|---|---|---|
| Mamba-2 (GPT-NeoX) | 0.567 | 0.78x (22% fewer tokens) |
| RoBERTa (BPE) | 0.726 | - |
| DeBERTa-v3 (SentencePiece) | 0.771 | 1.06x (6% more tokens) |

At the same 512-token limit, Mamba-2 encodes ~21% more mathematical content than RoBERTa.

---

### 1.5 Build Phase 2 diagnostic sets

**Script:** `src/build_diagnostic_set.py`

Builds two controlled datasets for the Phase 2 operation clustering analysis.

**Broad set** (`data/processed/diagnostic_set.jsonl`) - 120 real MSE questions sampled from the test set. 15 samples per `(topic, operation)` cell across 2 topics x 4 operations. Each record: `text`, `topic`, `operation`, `qid`. Tests operation clustering in naturally-occurring math text.

**Tight synthetic set** (`data/processed/diagnostic_set_tight_synthetic.jsonl`) - 120 synthetic problems. 30 expression groups (e.g. `x²`, `sin(x)`, `e^x`, `ln(x)`) x 4 operations. Within each group, only the operation changes - the expression and template are identical (e.g. `Compute $\frac{d}{dx}[x^2]$` vs `Compute $\int x^2\,dx$`). Each record: `text`, `operation`, `group_id`, `expression`. The strictest possible test: if a model can't separate these, it cannot capture operation structure at all.

---

## Step 2 - Training

All three models are trained under identical conditions.

| | |
|---|---|
| **Dataset** | 314K triplets from ARQMath-3 - `src/triplet_dataset.py` (shared; only tokenizer differs per model) |
| **Loss** | InfoNCE contrastive loss, temperature τ=0.07, in-batch + explicit hard negatives |
| **Hard negatives** | Same topic, different operation - forces operation discrimination, not just subject matching |
| **Optimizer** | AdamW, lr=2e-5, weight_decay=0.01, gradient clip norm 1.0 |
| **Schedule** | Linear warmup (10% of steps) + cosine decay to 0 |
| **Effective batch** | 64 (batch size 16 x gradient accumulation 4) |
| **Precision** | bf16 |
| **Sequence length** | 512 tokens |
| **Max epochs** | 15 with early stopping - halts if val loss does not improve for 3 consecutive epochs |

Checkpoints saved to `results/<model>-<pooling>/best_model/` whenever val loss improves. Training logs (step-level loss, lr, elapsed time) written to `logs/<run>_train.jsonl`.

### Pooling strategies

A model forward pass produces one vector per token - `[batch, seq_len, hidden_dim]`. Pooling collapses this to a single sentence embedding `[batch, hidden_dim]` used for similarity search. 

**`cls`** - takes the vector at position 0 (`[CLS]` token for RoBERTa/DeBERTa):
```
[CLS]  find  the  derivative  of  x²  [SEP]
  ^--- use this, discard the rest
```
Pre-trained for masked language modeling, not retrieval, so CLS starts worse than random before fine-tuning. Not available for Mamba-2 (no `[CLS]` token).

**`mean`** - averages the vectors of all real (non-padding) tokens:
```
embedding = sum(token_vectors) / num_real_tokens
```
No single position is privileged. Works best for bidirectional encoders (RoBERTa, DeBERTa) because every token already encodes full-context information via self-attention - averaging blends rich representations from all positions. 

**`last_token`** - takes the vector at the final non-padding position:
```
[CLS]  find  the  derivative  of  x²  [SEP]  PAD  PAD
                                         ^--- use this
```
The natural pooling for SSMs like Mamba-2: the model processes tokens left-to-right and the final hidden state has compressed the entire sequence via recurrence. For bidirectional models (RoBERTa, DeBERTa), this position has no architectural significance - included only for cross-model ablation comparability.

---

### 2.1 RoBERTa

**Script:** `bash_scripts/roberta_train.sh`

```bash
sbatch bash_scripts/roberta_train.sh
```

Outputs to `results/roberta-base-<pooling>/`.

---

### 2.2 DeBERTa

**Script:** `bash_scripts/deberta_train.sh` 

```bash
sbatch bash_scripts/deberta_train.sh
```

Outputs to `results/deberta-v3-base-<pooling>/`.

**Status: Pending.**

---

### 2.3 Mamba-2

**Script:** `bash_scripts/mamba_train.sh`

```bash
sbatch bash_scripts/mamba_train.sh
```
Outputs to `results/mamba2-130m-<pooling>/`.

---

## Step 3 - Phase 1 Evaluation: Standard Retrieval Metrics

All eval scripts run against `data/processed/triplets_test.jsonl` (31,445 triplets). Each script evaluates both the zero-shot baseline (pre-trained weights, no fine-tuning) and the fine-tuned `best_model/` checkpoint.

---

### 3.1 Metrics

| Metric | Description | Random baseline |
|---|---|---|
| Pairwise accuracy | Fraction of triplets where `sim(anchor, pos) > sim(anchor, neg)` | 0.50 |
| Mean margin | Mean of `sim_pos − sim_neg` accuracy says whether positive wins; margin says by how much | ~0 |
| Mean pos sim / Mean neg sim | Absolute cosine similarities | - |
| NDCG@10 | Positive ranked in top 10 against ~31,445-candidate corpus | ~0 |
| MRR | Mean reciprocal rank against the same corpus | ~0 |
| Tokens/sec | Anchor embedding throughput (GPU-synced) - used to plot O(n) Mamba vs O(n²) Transformer latency curve | - |

The NDCG/MRR corpus is built from all unique positive texts in the test set. For each anchor, only its own positive is relevant; all others are distractors.

**Diagnosing results with pos/neg sim:**
- Both sims near 1.0, tiny margin -> embeddings are collapsed (every text looks the same - useless for retrieval)
- Pos sim substantially higher than neg sim, large margin -> healthy separation
- Both sims low, large margin -> model separates correctly but with weak absolute scores

---

### 3.2 RoBERTa

**Script:** `bash_scripts/roberta_eval.sh`

```bash
sbatch bash_scripts/roberta_eval.sh
```

Writes `eval_results.json` to each result directory.

Full results in [Results: RoBERTa](#results-roberta) below.

---

### 3.3 DeBERTa

**Script:** `bash_scripts/deberta_eval.sh`

```bash
sbatch bash_scripts/deberta_eval.sh
```

---

### 3.4 Mamba-2

**Script:** `bash_scripts/mamba_eval.sh`

```bash
sbatch bash_scripts/mamba_eval.sh
```

---

## Step 4 - Phase 2 Evaluation: Operational Similarity Analysis

**Script:** `src/phase2_eval.py`

```bash
python src/phase2_eval.py
```

This is the core hypothesis test. The question is not just whether models retrieve correctly, but whether their embedding spaces are *organized by operation*. Two differentiation problems should be closer to each other than to two integration problems, even when they are about the same mathematical topic.

The script auto-discovers all model checkpoints in `results/` and skips any that don't exist yet.

**For each available checkpoint x each diagnostic set, it computes:**

| Metric | What it measures |
|---|---|
| ARI (operation) | Do k-means clusters align with ground-truth operation labels? (0 = random, 1 = perfect) |
| Silhouette (operation) | How well-separated are embeddings by operation in the raw embedding geometry? |
| ARI (topic) | Same as above but for topic labels (broad set only) |
| Silhouette (topic) | Same as above but for topic labels (broad set only) |

Comparing ARI(operation) vs ARI(topic) on the broad set shows whether a model's embedding space is primarily organized by operation structure or surface topic.

The tight synthetic set (no topic variation) is the hardest test - all sentences share the same expression and template, so the only signal is the operation symbol itself.

**Outputs:**

| File | Contents |
|---|---|
| `results/phase2_results_broad.json` | Per-model ARI and silhouette scores on real MSE text |
| `results/phase2_results_tight_synthetic.json` | Per-model scores on controlled synthetic problems |

---

## Step 5 - Cross-model Comparison

**Script:** `src/compare_results.py`

```bash
python src/compare_results.py
```

Reads `eval_results.json` from all model directories and prints three side-by-side tables: pairwise metrics, NDCG@10/MRR, and latency. 

---

## Results: RoBERTa

Fine-tuned on 251,558 training triplets, evaluated on 31,445 test triplets.

---

### Training results

All 3 pooling runs completed. Random baseline ≈ log(32) ≈ 3.47 nats (batch=16, 2B=32 candidates per step). Val loss is evaluated every 500 steps; `best_model` is saved whenever val loss improves. Early stopping fires after 3 consecutive non-improving evaluations (patience=3).

**Best checkpoint summary:**

| Pooling | Best val loss | Best step | Stopped at epoch | Step-1 train loss |
|---|---|---|---|---|
| **mean** | **0.3360** | 39,500 | 12 | 3.414 |
| cls | 0.3865 | 40,500 | 11 | 3.723 |
| last_token | 0.3839 | 41,500 | 11 | 3.504 |

**Per-epoch train and val loss:**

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


**Initial loss analysis:**
- `mean` started at 3.414 - **below the random baseline** (3.47). Pre-trained mean-pooled RoBERTa already had structure useful for math retrieval before any fine-tuning.
- `last_token` started at 3.504 - near random. No architectural summarization role at this position in a bidirectional encoder.
- `cls` started at 3.723 - **above random**. `[CLS]` is pre-trained for MLM classification, not retrieval; pre-trained weights actively hurt before fine-tuning corrects them.

All three converge sharply in epochs 1-4 (val loss drops from 0.68-0.75 to ~0.40). From epoch 5 onward gains are marginal: `mean` improves by ~0.006 over epochs 5-11; `cls` and `last_token` improve by only ~0.001 over the same span and their train loss flattens around 0.50, indicating a capacity ceiling for single-vector summarization at those positions.

---

### Evaluation results

NDCG@10 and MRR rank each anchor against a full candidate pool of ~31,445 unique positive texts.

**Fine-tuned:**

| Pooling | Pairwise Acc | NDCG@10 | MRR | Mean Margin | Mean Pos Sim | Mean Neg Sim | Tokens/sec |
|---|---|---|---|---|---|---|---|
| **mean** | **0.9896** | **0.4675** | **0.4354** | 0.5209 | 0.5799 | 0.0589 | 318,356 |
| cls | 0.9869 | 0.4327 | 0.4030 | 0.5188 | 0.6378 | 0.1190 | 319,811 |
| last_token | 0.9871 | 0.4347 | 0.4042 | 0.5195 | 0.6293 | 0.1098 | 319,793 |

**Zero-shot baselines (no fine-tuning):**

| Pooling | Pairwise Acc | NDCG@10 | MRR | Mean Margin | Mean Pos Sim | Mean Neg Sim |
|---|---|---|---|---|---|---|
| mean | 0.6305 | 0.0267 | 0.0248 | 0.0104 | 0.9636 | 0.9532 |
| cls | 0.2869 | 0.5968 | 0.5910 | 0.0006 | 0.9985 | 0.9979 |
| last_token | 0.4977 | 0.0595 | 0.0584 | 0.0032 | 0.9646 | 0.9614 |

---

### Interpretation

**Fine-tuning effect:** All three poolings improve dramatically. Pairwise accuracy goes from 29-63% -> 98.7-98.9%; margin goes from ~0.001-0.010 -> ~0.52. Fine-tuning is essential for this task.

**Why `mean` wins:** RoBERTa is bidirectional - every token attends to every other, so every token's vector already encodes full-sentence context. Mean pooling aggregates all these rich representations equally. Neither `cls` (single token, pre-trained for the wrong task) nor `last_token` (no special architectural role in a bidirectional model) can match this. The gap is consistent from step 500 onward - structural, not a training artifact.

**The zero-shot CLS anomaly:** Zero-shot CLS has NDCG@10=0.597 - higher than any fine-tuned model - yet pairwise accuracy is 0.287 (worse than random) with margin 0.0006. Both `mean_pos_sim` and `mean_neg_sim` are ~0.999: the embedding space is nearly completely collapsed. This is not a contradiction. Pairwise accuracy tests the anchor against its **hard negative** (same topic, different operation) - with collapsed embeddings and near-zero margin, the hard negative scores infinitesimally higher 72% of the time. NDCG@10 ranks against ~31,445 diverse positives from across all topics. Even in a collapsed space, the anchor and its positive share specific vocabulary (same symbols, same variable names) from the same question thread - a micro-signal strong enough to place the correct positive in the top 10 ~60% of the time when competitors come from completely different topics. Against a same-topic hard negative, that signal is useless. High zero-shot CLS NDCG is an artifact, not a performance signal.

**`last_token` parity with `cls`:** After fine-tuning, both reach nearly identical metrics across all measures. Expected: for a bidirectional encoder, neither position has architectural significance for summarization. Both converge to a similar local optimum where fine-tuning repurposes a single token position as the whole-sentence summary.

**What fine-tuning actually does:** Post fine-tuning, `mean` has pos_sim=0.58, neg_sim=0.059 - a gap of ~0.52. The embedding space has been reorganized: similar math problems pulled together, same-topic different-operation pairs pushed apart.


