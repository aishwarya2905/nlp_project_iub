#!/bin/bash
#SBATCH --job-name=mamba_eval
#SBATCH --output=../logs/mamba_eval_%j.out
#SBATCH --error=../logs/mamba_eval_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=raregul@iu.edu
#SBATCH -p gpu
#SBATCH -A r00877
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4

# Usage:
#   CHECKPOINT=../results/mamba2-130m-mean/best_model POOLING=mean sbatch mamba_eval.sh
#   CHECKPOINT=../results/mamba2-130m-last_token/best_model POOLING=last_token sbatch mamba_eval.sh
#
# Progress:
#   All print() output goes to ../logs/mamba_eval_<jobid>.out  (tail -f to monitor)
#   Results written to <checkpoint-parent>/eval_results.json on completion

module load conda/25.3.0
source activate aml-math

CHECKPOINT=${CHECKPOINT:?'ERROR: CHECKPOINT must be set. Example: CHECKPOINT=../results/mamba2-130m-mean/best_model'}
POOLING=${POOLING:?'ERROR: POOLING must be set. Either mean or last_token'}

echo "Checkpoint : $CHECKPOINT"
echo "Pooling    : $POOLING"
echo "Job ID     : $SLURM_JOB_ID"
echo "Started    : $(date)"

cd ../src
python -u mamba_eval.py \
    --checkpoint "$CHECKPOINT" \
    --pooling "$POOLING"

echo "Finished   : $(date)"
