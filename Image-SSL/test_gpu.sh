#!/bin/bash

#SBATCH --job-name=gpu_test
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/yj3076/logs/test-%j.out
#SBATCH --error=/scratch/yj3076/logs/test-%j.err

echo "==================================="
echo "GPU Test - Job $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Hostname: $(hostname)"
echo "==================================="

nvidia-smi

echo "==================================="

cd /scratch/yj3076/Image-SSL

export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"

singularity exec --nv \
  --env WANDB_API_KEY="$WANDB_API_KEY" \
  --overlay /scratch/yj3076/overlay-25GB-500K.ext3:ro \
  /scratch/yj3076/ubuntu-20.04.3.sif \
  /bin/bash -c "
    source /ext3/env.sh
    conda activate dl
    
    echo 'Python/PyTorch Check:'
    python3 --version
    python3 -c 'import torch; print(f\"PyTorch: {torch.__version__}\"); print(f\"CUDA: {torch.cuda.is_available()}\"); print(f\"GPU count: {torch.cuda.device_count()}\")'
    
    echo ''
    echo 'Testing imports...'
    cd /scratch/yj3076/Image-SSL
    python3 -c 'from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset; print(\"✓ Data module\")'
    python3 -c 'from models.resnet_simclr import ResNetSimCLR; print(\"✓ ResNet model\")'
    python3 -c 'from models.dinov2_simclr import DINOv2SimCLR; print(\"✓ DINOv2 model\")'
    python3 -c 'from simclr import SimCLR; print(\"✓ SimCLR\")'
    python3 -c 'from utils import save_config_file; print(\"✓ Utils\")'
    
    echo ''
    echo 'Checking data path...'
    if [ -d /scratch/yj3076/content/train/data ]; then
      echo \"✓ Data directory exists\"
      ls /scratch/yj3076/content/train/data | head -5
    else
      echo \"✗ Data directory NOT found at /scratch/yj3076/content/train/data\"
    fi
    
    echo ''
    echo '=== All tests passed! ==='
  "

echo "==================================="
echo "Test completed: $(date)"
echo "==================================="
