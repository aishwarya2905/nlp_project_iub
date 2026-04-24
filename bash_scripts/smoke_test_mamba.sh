#!/bin/bash
# Smoke test for the Mamba-2 pipeline.
# Creates dummy triplets, runs a single-epoch finetune, then eval.
# Run from the project root: bash bash_scripts/smoke_test_mamba.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=== Mamba-2 Smoke Test ==="
echo "Project root: $PROJECT_ROOT"

# ------------------------------------------------------------------
# Step 1: Create dummy triplets
# ------------------------------------------------------------------
echo ""
echo "[1/3] Creating dummy triplets..."

python - <<'EOF'
import json, pathlib

triplets = [
    {
        "anchor":      f"What is the derivative of x to the power {i}?",
        "positive":    f"By the power rule, the derivative of x^{i} is {i}*x^{i-1}.",
        "negative":    f"To integrate x^{i} you get x^{i+1}/{i+1} + C.",
        "topic":       "calculus",
        "anchor_qid":  i,
        "anchor_op":   "differentiation",
        "negative_op": "integration",
    }
    for i in range(1, 21)
]

out = pathlib.Path("data/processed")
out.mkdir(parents=True, exist_ok=True)

splits = {
    "triplets_train.jsonl": triplets[:14],
    "triplets_val.jsonl":   triplets[14:17],
    "triplets_test.jsonl":  triplets[17:],
}
for fname, rows in splits.items():
    (out / fname).write_text("\n".join(json.dumps(r) for r in rows))
    print(f"  Written {len(rows)} triplets -> data/processed/{fname}")

print("Dummy triplets ready.")
EOF

# ------------------------------------------------------------------
# Step 2: Finetune
# ------------------------------------------------------------------
echo ""
echo "[2/3] Running finetune (1 epoch, batch=2, max_len=64)..."

cd "$PROJECT_ROOT/src"

python mamba_finetune.py \
    --model state-spaces/mamba2-130m \
    --pooling mean \
    --epochs 1 \
    --batch-size 2 \
    --grad-accum 1 \
    --max-len 64 \
    --val-every 2 \
    --output-dir ../results/mamba-smoke-test

# ------------------------------------------------------------------
# Step 3: Eval
# ------------------------------------------------------------------
echo ""
echo "[3/3] Running eval..."

python mamba_eval.py \
    --checkpoint ../results/mamba-smoke-test/best_model \
    --pooling mean \
    --max-len 64 \
    --batch-size 2 \
    --output-dir ../results/mamba-smoke-test

echo ""
echo "=== Smoke test complete ==="
echo "Results: $PROJECT_ROOT/results/mamba-smoke-test/eval_results.json"
