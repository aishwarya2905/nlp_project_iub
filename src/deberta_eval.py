"""
Evaluation script for fine-tuned DeBERTa dense retriever.

Retrieval metrics (Phase 1):
  - Pairwise accuracy: sim(anchor, positive) > sim(anchor, negative)
  - Margin: mean and median of (sim_pos - sim_neg)
  - Mean positive cosine sim / mean negative cosine sim

Also tracks inference latency vs sequence length (per professor feedback).

Saves:
  <output-dir>/eval_results.json   — all metrics + run metadata

Usage:
    python src/deberta_eval.py \\
        --checkpoint results/deberta-v3-base-cls/best_model \\
        --pooling mean \\
        --test-file data/processed/triplets_test.jsonl \\
        --output-dir results/deberta-v3-base-cls
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, DebertaV2Tokenizer

from constants import PROJECT_ROOT
from triplet_dataset import TripletDataset, collate_fn


# ---------------------------------------------------------------------------
# Pooling (same implementation as deberta_finetune.py)
# ---------------------------------------------------------------------------

def pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor, strategy: str) -> torch.Tensor:
    if strategy == "cls":
        return hidden_states[:, 0, :]

    elif strategy == "mean":
        mask = attention_mask.unsqueeze(-1).float()
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    elif strategy == "last_token":
        lengths = attention_mask.sum(dim=1) - 1          # [B]
        B, _, D = hidden_states.shape
        idx = lengths.view(B, 1, 1).expand(B, 1, D)
        return hidden_states.gather(dim=1, index=idx).squeeze(1)

    else:
        raise ValueError(f"Unknown pooling strategy: {strategy!r}")


def embed_batch(
    model: AutoModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    """Returns L2-normalised embeddings [B, D]."""
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        emb = pool(hidden, attention_mask, pooling)
        return F.normalize(emb, p=2, dim=-1)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def compute_retrieval_metrics(
    model: AutoModel,
    loader: DataLoader,
    device: torch.device,
    pooling: str,
    latency_log: list[dict],
) -> dict:
    """
    For each triplet: embed anchor, positive, negative.
    Compute pairwise accuracy and cosine similarity statistics.
    Latency is measured on the anchor pass (clean signal, no other work mixed in).
    """
    sim_pos_all: list[float] = []
    sim_neg_all: list[float] = []
    correct: list[int] = []

    model.eval()
    for batch in loader:
        a_ids  = batch["anchor_input_ids"].to(device)
        a_mask = batch["anchor_attention_mask"].to(device)
        p_ids  = batch["positive_input_ids"].to(device)
        p_mask = batch["positive_attention_mask"].to(device)
        n_ids  = batch["negative_input_ids"].to(device)
        n_mask = batch["negative_attention_mask"].to(device)

        # Time the anchor embedding only for a clean latency signal
        t0 = time.time()
        a_emb = embed_batch(model, a_ids, a_mask, pooling)
        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_ms = (time.time() - t0) * 1000
        mean_seq_len = float(a_mask.sum(dim=1).float().mean().item())
        tokens_total = int(a_mask.sum().item())
        latency_log.append({
            "batch_size": a_ids.size(0),
            "mean_seq_len": round(mean_seq_len, 1),
            "batch_ms": round(batch_ms, 2),
            "tokens_per_sec": round(tokens_total / (batch_ms / 1000 + 1e-9), 1),
        })

        p_emb = embed_batch(model, p_ids, p_mask, pooling)
        n_emb = embed_batch(model, n_ids, n_mask, pooling)

        sim_pos = (a_emb * p_emb).sum(dim=-1)   # [B] cosine sim (vectors are normalised)
        sim_neg = (a_emb * n_emb).sum(dim=-1)   # [B]

        sim_pos_all.extend(sim_pos.cpu().tolist())
        sim_neg_all.extend(sim_neg.cpu().tolist())
        correct.extend((sim_pos > sim_neg).int().cpu().tolist())

    arr_pos = np.array(sim_pos_all)
    arr_neg = np.array(sim_neg_all)
    arr_correct = np.array(correct)

    return {
        "pairwise_accuracy": float(arr_correct.mean()),
        "mean_positive_sim": float(arr_pos.mean()),
        "mean_negative_sim": float(arr_neg.mean()),
        "mean_margin": float((arr_pos - arr_neg).mean()),
        "median_margin": float(np.median(arr_pos - arr_neg)),
        "n_triplets": len(arr_correct),
    }


def summarise_latency(latency_log: list[dict]) -> dict:
    if not latency_log:
        return {}
    ms_per_token = [
        e["batch_ms"] / (e["mean_seq_len"] * e["batch_size"])
        for e in latency_log
    ]
    tps = [e["tokens_per_sec"] for e in latency_log]
    seq_lens = [e["mean_seq_len"] for e in latency_log]
    return {
        "mean_ms_per_token": round(float(np.mean(ms_per_token)), 4),
        "mean_tokens_per_sec": round(float(np.mean(tps)), 1),
        "median_tokens_per_sec": round(float(np.median(tps)), 1),
        "seq_len_range": [round(min(seq_lens), 1), round(max(seq_lens), 1)],
        "n_batches": len(latency_log),
        "per_batch": latency_log,   # kept for plotting latency vs seq_len
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"Device: {device} | pooling: {args.pooling}")

    # --- Load tokenizer & model ---
    checkpoint = Path(args.checkpoint)
    tokenizer = DebertaV2Tokenizer.from_pretrained(checkpoint)
    tokenizer.padding_side = "right"

    print(f"Loading model from {checkpoint} ...")
    model = AutoModel.from_pretrained(checkpoint, torch_dtype=dtype).to(device)
    model.eval()

    # --- Dataset & loader ---
    test_ds = TripletDataset(args.test_file, tokenizer, args.max_len)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    print(f"Test set: {len(test_ds)} triplets")

    # --- Retrieval metrics ---
    print("Computing retrieval metrics ...")
    latency_log: list[dict] = []
    metrics = compute_retrieval_metrics(model, test_loader, device, args.pooling, latency_log)
    print(f"  Pairwise accuracy : {metrics['pairwise_accuracy']:.4f}")
    print(f"  Mean margin       : {metrics['mean_margin']:.4f}")
    print(f"  Mean pos sim      : {metrics['mean_positive_sim']:.4f}")
    print(f"  Mean neg sim      : {metrics['mean_negative_sim']:.4f}")

    latency = summarise_latency(latency_log)
    print(f"  Tokens/sec (median): {latency.get('median_tokens_per_sec', 'N/A')}")

    # --- Save ---
    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "pooling": args.pooling,
        "max_len": args.max_len,
        "test_file": str(args.test_file),
        "retrieval_metrics": metrics,
        "latency": latency,
    }

    results_path = output_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate fine-tuned DeBERTa retriever")

    p.add_argument("--checkpoint",  required=True,
                   help="Path to saved model checkpoint (best_model/ or final_model/)")
    p.add_argument("--pooling",     choices=["cls", "mean", "last_token"], required=True,
                   help="Must match the pooling used during training")
    p.add_argument("--test-file",   default="data/processed/triplets_test.jsonl")
    p.add_argument("--output-dir",  default=None,
                   help="Where to write eval_results.json. Defaults to checkpoint's parent directory.")
    p.add_argument("--batch-size",  type=int, default=32,
                   help="Larger batch is fine at eval (no gradients stored)")
    p.add_argument("--max-len",     type=int, default=512)

    args = p.parse_args()

    if args.output_dir is None:
        args.output_dir = str(Path(args.checkpoint).parent)

    for attr in ("test_file",):
        path = Path(getattr(args, attr))
        if not path.is_absolute():
            setattr(args, attr, str(PROJECT_ROOT / path))

    return args


if __name__ == "__main__":
    evaluate(parse_args())
