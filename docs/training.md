# Training Reference — `mamba_dataset.py` & `mamba_finetune.py`

---

## `src/mamba_dataset.py`

### What it does

Reads a `.jsonl` triplet file (one JSON object per line, produced by `build_triplets.py`) and returns tokenized PyTorch tensors for each (anchor, positive, negative) triplet. Also passes raw metadata fields through to the DataLoader, which the eval script uses for grouping.

### Class: `TripletDataset(jsonl_path, tokenizer, max_len=512)`

| Parameter | Description |
|-----------|-------------|
| `jsonl_path` | Path to `triplets_train.jsonl`, `triplets_val.jsonl`, or `triplets_test.jsonl` |
| `tokenizer` | A HuggingFace tokenizer with `pad_token` and `padding_side` already configured (see below) |
| `max_len` | Maximum tokens per text. Anything longer is silently truncated from the right. Default 512 |

**Tokenizer setup** (done in the training script before constructing the dataset):
```python
tokenizer = AutoTokenizer.from_pretrained("state-spaces/mamba2-130m")  # or mamba2-1.3b
tokenizer.pad_token = tokenizer.eos_token   # Mamba-2 has no dedicated padding token
tokenizer.padding_side = "right"            # pad after real tokens, not before
```

**Why right-padding?** Mamba-2's tokenizer defaults to left-padding (tokens pushed to the right end of the sequence) because it was designed for text generation, where you typically want the model to predict the next token at the very end. For our use case we are *encoding* sentences, and left-padding causes two problems:

1. **Mean pooling** — we exclude padding positions by multiplying by the attention mask. With left-padding the real tokens are at the *end* and the mask indexing still works, but it's confusing and error-prone.
2. **Last-token pooling** — we want the hidden state at the last *real* token. With right-padding that index is always `sum(attention_mask) - 1`, which is simple and correct. With left-padding you would need a different formula.

Right-padding is the standard for sentence encoding models (BERT, RoBERTa all use it), so we override the Mamba tokenizer default.

**What `__getitem__` returns:**

```python
{
    # Shape [max_len] int tensors — token IDs
    "anchor_input_ids":        tensor,
    "positive_input_ids":      tensor,
    "negative_input_ids":      tensor,
    # Shape [max_len] tensors — 1 for real tokens, 0 for padding
    "anchor_attention_mask":   tensor,
    "positive_attention_mask": tensor,
    "negative_attention_mask": tensor,
    # Raw metadata — strings/ints, NOT tensors
    "anchor_qid":   int,    # question ID, for deduplication in eval
    "topic":        str,    # e.g. "calculus"
    "anchor_op":    str,    # e.g. "differentiation" (empty string if unlabeled)
    "negative_op":  str,    # operation of the negative example
}
```

### Function: `collate_fn(batch)`

Passed to the DataLoader to combine a list of individual items into one batched dict. Stacks the tensor fields into shape `[batch_size, max_len]` and collects metadata into Python lists. PyTorch's default collation cannot handle mixed tensor/string fields in one dict — this function handles that.

```python
loader = DataLoader(dataset, batch_size=16, collate_fn=collate_fn)
```

---

## `src/mamba_finetune.py`

### Quick start

```bash
# From the project root:
python src/mamba_finetune.py --model state-spaces/mamba2-130m --pooling mean
```

Defaults fill in the rest (train/val files, output directory, hyperparameters).

### All arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `state-spaces/mamba2-130m` | HuggingFace model ID. Use `state-spaces/mamba2-1.3b` for the large run |
| `--pooling` | *(required)* | `mean` or `last_token` — determines which model variant is trained. See pooling section |
| `--train-file` | `data/processed/triplets_train.jsonl` | |
| `--val-file` | `data/processed/triplets_val.jsonl` | |
| `--output-dir` | auto | Defaults to `results/<model-slug>-<pooling>/` |
| `--batch-size` | `16` | Triplets per GPU step. Each triplet = 3 forward passes |
| `--grad-accum` | `4` | Gradient accumulation. Optimizer updates every `16 × 4 = 64` effective triplets |
| `--lr` | `2e-5` | AdamW learning rate |
| `--epochs` | `3` | Full passes over training data |
| `--max-len` | `512` | Token limit per text |
| `--temperature` | `0.07` | InfoNCE temperature — see loss section |
| `--warmup-ratio` | `0.1` | Fraction of total steps for linear warmup before cosine decay |
| `--val-every` | `500` | Run validation every N optimizer steps |

### Pooling strategies

Mamba-2 has no `[CLS]` token (unlike BERT-style encoders). To get one embedding vector from a sequence, we pool the per-token hidden states output by the model.

**`mean` pooling:**
Average the hidden states of all real (non-padding) tokens.
```
embedding = mean over t of hidden_state[t]  (excluding padding positions)
```
Treats every token equally. Standard for sentence embeddings and directly analogous to mean-pooling in Transformer encoders.

**`last_token` pooling:**
Take the hidden state at the final real token in the sequence.
```
embedding = hidden_state[last non-padding position]
```
In a causal SSM like Mamba-2, each hidden state at position `t` has processed all tokens `0 … t`. So the hidden state at the last real token has "read" the entire input — it is the natural summary state for the sequence. One motivation here: in many math problems the actual task is stated at the end ("… find the derivative of the above"). Last-token pooling may give that position disproportionate weight.

**Why are these separate training runs, not just different inference options?**
Pooling happens during the forward pass and the loss gradient flows back through it into the model weights. A model trained with `mean` pooling learns to put useful information at every token position. A model trained with `last_token` pooling learns to compress everything into the final position. The resulting model weights are genuinely different. Reporting them as "Mamba-2 (mean)" and "Mamba-2 (last-token)" in the results table is correct experimental design — they are not the same model.

### Loss function: InfoNCE

InfoNCE is the standard contrastive loss for dense retrieval. It is also called NT-Xent, and is the same loss used in CLIP and SimCLR.

**Why InfoNCE instead of triplet loss?**
Triplet loss compares one anchor to one positive and one negative at a time. InfoNCE uses *all* items in the batch simultaneously, so every anchor is compared against `B-1` other positives and `B` hard negatives in one step. This makes much better use of each batch — the gradient signal is richer with no extra compute.

**Step by step:**

1. For a batch of B triplets, embed and L2-normalize all 3B texts → anchors `A [B,D]`, positives `P [B,D]`, negatives `N [B,D]`.

2. Build a candidate pool: `C = [P ; N]` → `[2B, D]`. This puts all positives first, all negatives second.

3. Compute a similarity matrix `S = A @ C.T / τ` → shape `[B, 2B]`. Each entry `S[i][j]` is the cosine similarity between anchor `i` and candidate `j`, scaled by temperature `τ`.

4. The correct match for anchor `i` is candidate `i` (the i-th row of `P`, sitting at index `i` in `C`). So the target label for row `i` is simply `i`.

5. Apply cross-entropy: `loss = CrossEntropy(S, labels=[0, 1, ..., B-1])`. Cross-entropy pushes `S[i][i]` (the score for the true positive) to be large relative to all `S[i][j]` for `j ≠ i`.

The off-diagonal positives (`P[j]` for `j ≠ i`) naturally become extra negatives for anchor `i`. Each anchor therefore sees `(B-1) + B = 2B-1` negatives: `B-1` soft negatives (other anchors' positives) and `B` hard negatives (the explicit same-topic, different-operation answers).

**Temperature `τ = 0.07`:**
Before the softmax inside cross-entropy, all logits are divided by `τ`. A small `τ` produces a sharper softmax — the model is forced to make the correct match *much* higher-scoring than all others, not just slightly higher. Too small → training instability; too large → weak signal. `0.07` is the value from CLIP and is the standard starting point for contrastive retrieval models.

### Optimizer, scheduler, and precision

**AdamW:** Standard for fine-tuning pretrained language models. 

**Linear warmup + cosine decay:** The learning rate starts at 0, linearly ramps up to `--lr` over the first 10% of optimizer steps, then follows a cosine curve back toward 0. The warmup prevents large destructive updates in the first steps when the model hasn't yet adapted to the new loss landscape.

**Gradient clipping at norm 1.0:** If the gradient norm exceeds 1.0, it is rescaled down. Contrastive losses can occasionally produce large gradients; clipping prevents training instability without stopping the update entirely.

**bfloat16 (bf16):** On A100/H100 the model and all forward/backward passes use bf16 instead of float32. bf16 uses half the memory. Unlike float16, bf16 has the same exponent range as float32 (just less precision in the mantissa), making it stable for training without loss scaling tricks.

### Checkpointing and outputs

| File | When | Contents |
|------|------|----------|
| `results/<run>/best_model/` | Every time val loss improves | Model weights + tokenizer |
| `results/<run>/final_model/` | End of training | Model weights + tokenizer |
| `results/<run>/run_config.json` | End of training | All CLI args + best val loss |
| `logs/<run>_train.jsonl` | Every optimizer step | `epoch, global_step, train_loss, lr, elapsed_s` |

**Use `best_model/` for evaluation**, not `final_model/` — the best checkpoint by validation loss is almost always better than the last epoch.

**Monitoring during training:**
```bash
# Live output (everything the script prints):
tail -f logs/mamba_train_<jobid>.out

# Structured loss curve (one JSON line per step):
tail -f logs/mamba2-130m-mean_train.jsonl
```