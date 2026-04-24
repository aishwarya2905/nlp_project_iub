#!/bin/bash
#SBATCH --job-name=mamba_train
#SBATCH --output=../logs/mamba_train_%j.out
#SBATCH --error=../logs/mamba_train_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=raregul@iu.edu
#SBATCH -p gpu
#SBATCH -A r00877
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8

# Usage:
#   MODEL=state-spaces/mamba2-130m POOLING=mean sbatch mamba_train.sh
#   MODEL=state-spaces/mamba2-130m POOLING=last_token sbatch mamba_train.sh
#   MODEL=state-spaces/mamba2-1.3b POOLING=mean sbatch mamba_train.sh
#   MODEL=state-spaces/mamba2-1.3b POOLING=last_token sbatch mamba_train.sh
#
# Progress:
#   All print() output goes to ../logs/mamba_train_<jobid>.out  (tail -f to monitor)
#   Structured step-level loss log: ../logs/<run-name>_train.jsonl  (flushed after every step)

module load conda/25.3.0
source activate aml-math

MODEL=${MODEL:-state-spaces/mamba2-130m}
POOLING=${POOLING:-mean}

echo "Model   : $MODEL"
echo "Pooling : $POOLING"
echo "Job ID  : $SLURM_JOB_ID"
echo "Started : $(date)"

cd ../src
# -u = unbuffered stdout so output appears in .out immediately even if job is killed
python -u mamba_finetune.py \
    --model "$MODEL" \
    --pooling "$POOLING"

echo "Finished: $(date)"
