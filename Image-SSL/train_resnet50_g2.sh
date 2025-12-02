#!/bin/bash
#SBATCH --job-name=ssl_r50_g2
#SBATCH --account=class
#SBATCH --partition=g2-standard-48
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/yj3076/logs/resnet50_g2-%j.out
#SBATCH --error=/scratch/yj3076/logs/resnet50_g2-%j.err

cd /scratch/yj3076/Image-SSL
source /scratch/yj3076/miniconda3/etc/profile.d/conda.sh
conda activate ssl_project
export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"
wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1

echo "=== Training on g2-standard-48 with 4 GPUs ==="
nvidia-smi

# Multi-GPU training with torch.distributed
python -m torch.distributed.launch --nproc_per_node=4 run.py -data /scratch/yj3076/content/data/train -dataset-name local --arch resnet50 --seed 420 --epochs 200 --enable-wandb --wandb-project ssl-resnet50-g2-training --wandb-entity yashj3291-new-york-university --log-dir /scratch/yj3076/logs/runs_SSL/resnet50_g2 -b 256 -j 12 --method simclr --lr 0.002 --optimizer adam --fp16-precision --out_dim 128 --temperature 0.1

echo "Training complete!"
