#!/bin/bash
#SBATCH --job-name=ssl_r18_sing
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/logs/r18_sing-%j.out
#SBATCH --error=/scratch/%u/logs/r18_sing-%j.err

# Correct paths
SINGULARITY_IMAGE="/scratch/$USER/ubuntu-20.04.1.sif"
OVERLAY="/scratch/$USER/overlay-2GB-100K.ext3"
PROJECT_DIR="/scratch/$USER/Image-SSL"

# Execute with --nv flag for GPU support
singularity exec --nv --overlay ${OVERLAY}:rw ${SINGULARITY_IMAGE} /bin/bash -c "
    # Activate conda environment
    source /home/$USER/miniconda3/etc/profile.d/conda.sh
    conda activate dino
    
    cd ${PROJECT_DIR}
    
    # Set up wandb
    export WANDB_API_KEY='095e8bc87f4707913387d2f484bbd8fa40340798'
    wandb login --relogin \$WANDB_API_KEY >/dev/null 2>&1
    
    # Run training
    python run.py \
        -data /scratch/$USER/content/data/train \
        -dataset-name local \
        --arch resnet18 \
        --seed 420 \
        --epochs 200 \
        --enable-wandb \
        --wandb-project ssl-resnet18-burst \
        --wandb-entity yashj3291-new-york-university \
        --log-dir /scratch/$USER/logs/runs_SSL/resnet18_sing \
        -b 512 \
        -j 8 \
        --method simclr \
        --lr 0.001 \
        --optimizer adam \
        --fp16-precision \
        --out_dim 128 \
        --temperature 0.1
"