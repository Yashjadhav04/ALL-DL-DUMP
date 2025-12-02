#!/bin/bash
#SBATCH --job-name=resnet50-dinov2aug
#SBATCH --partition=a100_1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/yj3076/logs/resnet50_dinov2aug_%j.out
#SBATCH --error=/scratch/yj3076/logs/resnet50_dinov2aug_%j.err

cd /scratch/yj3076/Image-SSL

# Activate conda
source /home/yj3076/miniconda3/etc/profile.d/conda.sh
conda activate sslproject || echo "Conda env not found"

# Export WandB key
export WANDB_API_KEY=095e8bc87f4707913387d2f484bbd8fa40340798
wandb login --relogin $WANDB_API_KEY > /dev/null 2>&1

# Train ResNet50 with DINOv2 augmentations
python run.py \
  -data /scratch/yj3076/content/data/train \
  -dataset-name local \
  --arch resnet50 \
  --seed 420 \
  --epochs 200 \
  --enable-wandb \
  --wandb-project ssl-resnet50-dinov2aug \
  --wandb-entity yashj3291-new-york-university \
  --log-dir /scratch/yj3076/logs/runs_SSL/resnet50_dinov2aug \
  -b 256 \
  -j 8 \
  --method simclr \
  --lr 0.0003 \
  --optimizer adam \
  --fp16-precision \
  --out_dim 128 \
  --temperature 0.07
