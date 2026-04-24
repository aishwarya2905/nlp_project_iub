#!/bin/bash
#SBATCH --job-name=deberta_train
#SBATCH --output=../logs/deberta_train_%j.out
#SBATCH --error=../logs/deberta_train_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=
#SBATCH -p gpu
#SBATCH -A
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8

MODEL=${MODEL:-microsoft/deberta-v3-base}
POOLINGS=("cls" "mean" "last_token")

echo "Model    : $MODEL"
echo "Poolings : ${POOLINGS[*]}"
echo "Job ID   : $SLURM_JOB_ID"

cd ../src

for POOLING in "${POOLINGS[@]}"; do
    echo ""
    echo "Training pooling: $POOLING"
    python -u deberta_finetune.py \
        --model "$MODEL" \
        --pooling "$POOLING"
    echo "Done with pooling: $POOLING"
done

echo ""
echo "All pooling strategies complete!"
