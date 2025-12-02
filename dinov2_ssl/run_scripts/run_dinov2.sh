#!/bin/bash
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=g2-standard-12
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --requeue

module load anaconda3
source activate ssl_env   # change if your env is different

python /scratch/yj3076/dinov2_ssl/train_ssl.py
