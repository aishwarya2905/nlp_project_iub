#!/bin/bash
#SBATCH --job-name=deberta_eval
#SBATCH --output=../logs/deberta_eval_%j.out
#SBATCH --error=../logs/deberta_eval_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=
#SBATCH -p gpu
#SBATCH -A
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4

MODEL=${MODEL:-microsoft/deberta-v3-base}
MODEL_SLUG=${MODEL_SLUG:-deberta-v3-base}
POOLINGS=("cls" "mean" "last_token")

echo "Model    : $MODEL"
echo "Poolings : ${POOLINGS[*]}"
echo "Job ID   : $SLURM_JOB_ID"
echo "Started  : $(date)"

for POOLING in "${POOLINGS[@]}"; do
    CHECKPOINT="../results/${MODEL_SLUG}-${POOLING}/best_model"
    echo ""
    echo "Evaluating pooling: $POOLING"
    echo "Checkpoint: $CHECKPOINT"
    python -u deberta_eval.py \
        --checkpoint "$CHECKPOINT" \
        --pooling "$POOLING"
    echo "Done with pooling: $POOLING at $(date)"
done

echo ""
echo "All pooling strategies complete: $(date)"
