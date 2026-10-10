#!/bin/bash
#SBATCH --qos=h200-1day
#SBATCH --partition=h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --output=logs/darcy_%x_%j.out
#SBATCH --error=logs/darcy_%x_%j.err
set -euo pipefail

MODEL="${1:-flowers_darcy}"
EXTRA="${2:-}"
EPOCHS="${3:-500}"

module purge
module load Python/3.11.5-GCCcore-13.2.0
module load CUDA/12.6.0
cd ~/thesis/Flowers-GNN
source .venv/bin/activate
mkdir -p outputs logs
nvidia-smi

echo "=== MODEL=$MODEL EPOCHS=$EPOCHS EXTRA=$EXTRA ==="

python -u train_static.py data=darcy model=$MODEL train=static \
    train.epochs=$EPOCHS experiment.wandb_mode=online $EXTRA

echo "finished $(date)"
