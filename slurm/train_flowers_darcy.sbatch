#!/bin/bash
#SBATCH --job-name=flowers_darcy
#SBATCH --qos=h200-1day
#SBATCH --partition=h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --output=logs/darcy.%j.out
#SBATCH --error=logs/darcy.%j.err

set -euo pipefail
echo "Job started on $(date), node $SLURM_NODELIST, id $SLURM_JOB_ID"

module purge
module load Python/3.11.5-GCCcore-13.2.0
module load CUDA/12.6.0

cd ~/thesis/Flowers-GNN
source .venv/bin/activate
mkdir -p outputs logs
nvidia-smi

EPOCHS=${EPOCHS:-500}
WANDB=${WANDB:-online}

LATEST_CKPT=""
CKPT_DIR=$(ls -td outputs/flowers_darcy_darcy_* 2>/dev/null | head -1 || true)
if [ -n "$CKPT_DIR" ] && [ -d "$CKPT_DIR/checkpoints" ]; then
    LATEST_CKPT=$(ls -t "$CKPT_DIR/checkpoints"/epoch_*.pt 2>/dev/null | head -1 || true)
fi
if [ -n "$LATEST_CKPT" ]; then
    echo "Resuming from $LATEST_CKPT"; RESUME_ARG="resume_from=$LATEST_CKPT"
else
    echo "Fresh run"; RESUME_ARG=""
fi

python -u train_static.py \
    data=darcy \
    model=flowers_darcy \
    train=static \
    train.epochs=$EPOCHS \
    data.num_workers=4 \
    experiment.wandb_mode=$WANDB \
    $RESUME_ARG

echo "Job finished on $(date)"
