#!/bin/bash
#SBATCH --job-name=ssl_r50_burst
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/logs/resnet50_burst-%j.out
#SBATCH --error=/scratch/%u/logs/resnet50_burst-%j.err

cd /scratch/$USER/Image-SSL

if [ -f /scratch/$USER/miniconda3/etc/profile.d/conda.sh ]; then
    source /scratch/$USER/miniconda3/etc/profile.d/conda.sh
    conda activate ssl_project || echo "Conda env ssl_project not found on burst"
else
    echo "Miniconda not found on burst under /scratch/$USER/miniconda3"
fi

export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"
wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1 || echo "WandB login failed"

python run.py -data /scratch/$USER/content/data/train -dataset-name local --arch resnet50 --seed 420 --epochs 200 --enable-wandb --wandb-project ssl-resnet50-burst --wandb-entity yashj3291-new-york-university --log-dir /scratch/$USER/logs/runs_SSL/resnet50_burst -b 256 -j 8 --method simclr --lr 0.0005 --optimizer adam --fp16-precision --out_dim 128 --temperature 0.1
