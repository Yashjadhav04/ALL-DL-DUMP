#!/bin/bash
#SBATCH --job-name=ssl_r50_sing
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/logs/r50_sing-%j.out
#SBATCH --error=/scratch/%u/logs/r50_sing-%j.err

mkdir -p /scratch/$USER/logs

# Correct paths for your setup
SINGULARITY_IMAGE="/scratch/work/public/singularity/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif"
OVERLAY="/scratch/$USER/ssl-singularity/ssl_env.ext3"
PROJECT_DIR="/scratch/$USER/Image-SSL"

# Execute inside container
singularity exec --nv --overlay ${OVERLAY}:ro ${SINGULARITY_IMAGE} /bin/bash -c "
    source /ext3/env.sh
    cd ${PROJECT_DIR}
    
    export WANDB_API_KEY='095e8bc87f4707913387d2f484bbd8fa40340798'
    wandb login --relogin \$WANDB_API_KEY >/dev/null 2>&1

    echo 'Starting training...'
    python run.py \
    -data /scratch/$USER/content/data/train \
    -dataset-name local \
    --arch resnet50 \
    --seed 420 \
    --epochs 200 \
    --enable-wandb \
    --wandb-project ssl-resnet50-burst \
    --wandb-entity yashj3291-new-york-university \
    --log-dir /scratch/$USER/logs/runs_SSL/resnet50_sing \
    -b 256 -j 8 \
    --method simclr \
    --lr 0.0005 \
    --optimizer adam \
    --fp16-precision \
    --out_dim 128 \
    --temperature 0.1
"
