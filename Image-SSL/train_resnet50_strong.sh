#!/bin/bash
#SBATCH --job-name=ssl_r50_strong
#SBATCH --account=class
#SBATCH --partition=rtx8000
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=20:00:00
#SBATCH --output=/scratch/yj3076/logs/resnet50_strong-%j.out
#SBATCH --error=/scratch/yj3076/logs/resnet50_strong-%j.err

echo "ResNet50 Strong Augs Started: $(date)"
nvidia-smi

cd /scratch/yj3076/Image-SSL
source /scratch/yj3076/miniconda3/etc/profile.d/conda.sh
conda activate ssl_project

export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"
wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1

python /scratch/yj3076/Image-SSL/run.py \
  -data /scratch/yj3076/content/data/train \
  -dataset-name local \
  --arch resnet50 \
  --seed 421 \
  --epochs 200 \
  --enable-wandb \
  --wandb-project ssl-resnet50-strong-training \
  --wandb-entity yashj3291-new-york-university \
  --log-dir /scratch/yj3076/logs/runs_SSL/resnet50_strong \
  -b 256 \
  -j 8 \
  --method simclr \
  --lr 0.0005 \
  --optimizer adam \
  --fp16-precision \
  --out_dim 128 \
  --temperature 0.15

echo "Training finished: $(date)"
