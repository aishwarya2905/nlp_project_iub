#!/bin/bash
#SBATCH --job-name=roberta_train
#SBATCH --output=../logs/roberta_train_%j.out
#SBATCH --error=../logs/roberta_train_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=
#SBATCH -p gpu
#SBATCH -A 
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=23:30:00
#SBATCH --cpus-per-task=8

MODEL=${MODEL:-roberta-base}
POOLINGS=("cls" "mean" "last_token")

echo "Model    : $MODEL"
echo "Poolings : ${POOLINGS[*]}"
echo "Job ID   : $SLURM_JOB_ID"
echo "Started  : $(date)"
cd ../src

for POOLING in "${POOLINGS[@]}"; do
    echo ""
    echo "Training pooling: $POOLING"
    python -u roberta_finetune.py \
        --model "$MODEL" \
        --pooling "$POOLING"
    echo "Done with pooling: $POOLING at $(date)"
done

echo ""
echo "All pooling strategies complete!"