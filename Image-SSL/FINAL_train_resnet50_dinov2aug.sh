#!/bin/bash
#SBATCH --job-name=r50-dinov2aug
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/yj3076/logs/r50_dinov2aug_%j.out
#SBATCH --error=/scratch/yj3076/logs/r50_dinov2aug_%j.err

echo "=========================================="
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "=========================================="

cd /scratch/yj3076/Image-SSL

# Activate conda environment
if [ -f /scratch/yj3076/miniconda3/etc/profile.d/conda.sh ]; then
    source /scratch/yj3076/miniconda3/etc/profile.d/conda.sh
    conda activate sslproject
    echo "✅ Conda environment activated: sslproject"
else
    echo "❌ ERROR: Miniconda not found!"
    exit 1
fi

# Check Python and packages
echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

# Export WandB API key
export WANDB_API_KEY=095e8bc87f4707913387d2f484bbd8fa40340798
wandb login --relogin $WANDB_API_KEY > /dev/null 2>&1
echo "✅ WandB login successful"

# Count dataset images
IMG_COUNT=$(ls /scratch/yj3076/content/data/train_folder/train/ | wc -l)
echo "Dataset images found: $IMG_COUNT"

# Start training
echo "=========================================="
echo "Starting training..."
echo "=========================================="

python run.py \
  -data /scratch/yj3076/content/data/train_folder \
  -dataset-name local \
  --arch resnet50 \
  --seed 420 \
  --epochs 200 \
  --enable-wandb \
  --wandb-project ssl-resnet50-dinov2aug-FINAL \
  --wandb-entity yashj3291-new-york-university \
  --log-dir /scratch/yj3076/logs/runs_SSL/r50_dinov2aug \
  -b 256 \
  -j 8 \
  --method simclr \
  --lr 0.0003 \
  --optimizer adam \
  --fp16-precision \
  --out_dim 128 \
  --temperature 0.07 \
  --log-every-n-steps 100

echo "=========================================="
echo "Job finished at: $(date)"
echo "=========================================="
