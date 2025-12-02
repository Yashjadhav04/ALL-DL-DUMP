#!/bin/bash
#SBATCH --job-name=ssl_r50_burst
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80GB
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/yj3076/logs/resnet50_burst-%j.out
#SBATCH --error=/scratch/yj3076/logs/resnet50_burst-%j.err

cd /scratch/yj3076/Image-SSL
source /scratch/yj3076/miniconda3/etc/profile.d/conda.sh
conda activate ssl_project
export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"
wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1

python run.py -data /scratch/yj3076/content/data/train -dataset-name local --arch resnet50 --seed 420 --epochs 200 --enable-wandb --wandb-project ssl-resnet50-burst --wandb-entity yashj3291-new-york-university --log-dir /scratch/yj3076/logs/runs_SSL/resnet50_burst -b 256 -j 12 --method simclr --lr 0.0005 --optimizer adam --fp16-precision --out_dim 128 --temperature 0.1
