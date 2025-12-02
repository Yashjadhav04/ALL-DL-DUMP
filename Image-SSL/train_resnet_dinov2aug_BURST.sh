#!/bin/bash
#SBATCH --job-name=resnet50-dinov2aug
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/yj3076/logs/resnet50_dinov2aug_%j.out
#SBATCH --error=/scratch/yj3076/logs/resnet50_dinov2aug_%j.err

cd /scratch/yj3076/Image-SSL

# Activate conda on BURST
if [ -f /scratch/yj3076/miniconda3/etc/profile.d/conda.sh ]; then
    source /scratch/yj3076/miniconda3/etc/profile.d/conda.sh
    conda activate sslproject
else
    echo "Miniconda not found on burst"
fi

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
  --wandb-project ssl-resnet50-dinov2aug-burst \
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
