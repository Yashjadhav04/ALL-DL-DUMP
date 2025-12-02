#!/bin/bash
#SBATCH --job-name=ssl_resnet101
#SBATCH --account=class
#SBATCH --partition=a100_2
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40GB
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/yj3076/logs/resnet101-%j.out
#SBATCH --error=/scratch/yj3076/logs/resnet101-%j.err

cd /scratch/yj3076/Image-SSL
source /scratch/yj3076/miniconda3/etc/profile.d/conda.sh
conda activate ssl_project
export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"
wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1

python run.py -data /scratch/yj3076/content/data/train -dataset-name local --arch resnet101 --seed 420 --epochs 150 --enable-wandb --wandb-project ssl-resnet101-training --wandb-entity yashj3291-new-york-university --log-dir /scratch/yj3076/logs/runs_SSL/resnet101 -b 256 -j 8 --method simclr --lr 0.0003 --optimizer adam --fp16-precision --out_dim 128 --temperature 0.1
