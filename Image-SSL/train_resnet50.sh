#!/bin/bash

#SBATCH --job-name=ssl_resnet50
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/yj3076/logs/resnet50-%j.out
#SBATCH --error=/scratch/yj3076/logs/resnet50-%j.err

module purge

echo "==================================="
echo "ResNet50 SSL Training - A100"
echo "==================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
echo "==================================="

nvidia-smi

echo "==================================="

mkdir -p /scratch/yj3076/logs
mkdir -p /scratch/yj3076/runs_SSL/resnet50

cd /scratch/yj3076/Image-SSL

export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"

echo "WANDB_API_KEY set: ${WANDB_API_KEY:+yes}"

singularity exec --nv \
  --env WANDB_API_KEY="$WANDB_API_KEY",WANDB_MODE=online,WANDB_SILENT=true \
  --overlay /scratch/yj3076/overlay-25GB-500K.ext3:ro \
  /scratch/yj3076/ubuntu-20.04.3.sif \
  /bin/bash -lc "
    echo 'Inside Singularity container'
    source /ext3/env.sh
    conda activate dl
    
    echo 'Python/PyTorch info:'
    python3 --version
    python3 -c 'import torch; print(f\"PyTorch: {torch.__version__}\"); print(f\"CUDA available: {torch.cuda.is_available()}\"); print(f\"GPU count: {torch.cuda.device_count()}\")'
    
    echo 'Logging in to WandB...'
    wandb login --relogin \"\$WANDB_API_KEY\" >/dev/null 2>&1
    
    echo 'Starting training...'
    echo '==================================='
    
    python3 /scratch/yj3076/Image-SSL/run.py \
      -data /scratch/yj3076/content/train/data \
      -dataset-name local \
      --arch resnet50 \
      --seed 420 \
      --epochs 200 \
      --enable-wandb \
      --wandb-project ssl-resnet50-training \
      --wandb-entity yashj3291-new-york-university \
      --log-dir /scratch/yj3076/runs_SSL/resnet50 \
      -b 256 \
      -j 12 \
      --method simclr \
      --lr 0.0005 \
      --optimizer adam \
      --fp16-precision \
      --out_dim 128 \
      --temperature 0.1
  "

exit_code=$?
echo "==================================="
echo "Training finished with exit code: $exit_code"
echo "Date: $(date)"
echo "==================================="
exit $exit_code
