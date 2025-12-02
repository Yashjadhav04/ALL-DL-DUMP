#!/bin/bash
#SBATCH --job-name=ssl_multi_gpu
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128GB
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/logs/multi_gpu-%j.out
#SBATCH --error=/scratch/%u/logs/multi_gpu-%j.err

cd /scratch/$USER/Image-SSL

if [ -f /scratch/$USER/miniconda3/etc/profile.d/conda.sh ]; then
    source /scratch/$USER/miniconda3/etc/profile.d/conda.sh
    conda activate ssl_project || conda activate base
else
    echo "Miniconda not found"
    exit 1
fi

export WANDB_API_KEY="095e8bc87f4707913387d2f484bbd8fa40340798"
wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1

python -m torch.distributed.launch --nproc_per_node=2 --master_port=29500 run.py -data /scratch/$USER/content/data/train -dataset-name local --arch resnet18 --seed 420 --epochs 200 --enable-wandb --wandb-project ssl-resnet18-multi-gpu --wandb-entity yashj3291-new-york-university --log-dir /scratch/$USER/logs/runs_SSL/resnet18_multi_gpu -b 512 -j 16 --method simclr --lr 0.001 --optimizer adam --fp16-precision --out_dim 128 --temperature 0.1
