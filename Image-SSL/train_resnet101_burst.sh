#!/bin/bash
#SBATCH --job-name=ssl_r101_burst
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160GB
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/yj3076/logs/resnet101_burst-%j.out
#SBATCH --error=/scratch/yj3076/logs/resnet101_burst-%j.err

cd /scratch/yj3076/Image-SSL
source /scratch/yj3076/miniconda3/etc/profile.d/conda.sh
conda activate ssl_project
export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"
wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1

python run.py -data /scratch/yj3076/content/data/train -dataset-name local --arch resnet101 --seed 420 --epochs 150 --enable-wandb --wandb-project ssl-resnet101-burst --wandb-entity yashj3291-new-york-university --log-dir /scratch/yj3076/logs/runs_SSL/resnet101_burst -b 256 -j 24 --method simclr --lr 0.0003 --optimizer adam --fp16-precision --out_dim 128 --temperature 0.1
