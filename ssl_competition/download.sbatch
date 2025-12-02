#!/bin/bash
#SBATCH --job-name=ssl_download
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=4:00:00
#SBATCH --output=download_%j.log

module purge
module load python/intel/3.8.6

echo "Installing dependencies..."
pip install --user --upgrade datasets huggingface_hub pillow pyarrow

cd /scratch/yj3076/ssl_competition

echo "Starting download at $(date)"
python download_data.py
echo "Finished at $(date)"
