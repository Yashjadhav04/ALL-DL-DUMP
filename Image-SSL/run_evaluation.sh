#!/bin/bash
#SBATCH --job-name=ssl_eval
#SBATCH --account=class
#SBATCH --partition=rtx8000
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/yj3076/logs/eval-%j.out
#SBATCH --error=/scratch/yj3076/logs/eval-%j.err

# Usage: Update paths below and submit with sbatch

cd /scratch/yj3076/Image-SSL
source /scratch/yj3076/miniconda3/etc/profile.d/conda.sh
conda activate ssl_project

# Set paths
CHECKPOINT="/scratch/yj3076/logs/runs_SSL/resnet50/checkpoint_0200.pth.tar"
ARCH="resnet50"
TRAIN_DIR="/scratch/yj3076/content/data/train"  # Update with actual test set path
TEST_DIR="/scratch/yj3076/testset_1/test"       # Update with actual test set path

echo "========================================="
echo "Starting KNN Evaluation"
echo "========================================="

python evaluate_knn.py \
  --checkpoint $CHECKPOINT \
  --arch $ARCH \
  --train-dir $TRAIN_DIR \
  --test-dir $TEST_DIR \
  --output submission_knn.csv \
  --k 20 \
  --batch-size 256

echo "========================================="
echo "KNN Evaluation Complete!"
echo "Submission file: submission_knn.csv"
echo "========================================="

# Optionally run linear probe
# python linear_probe.py \
#   --checkpoint $CHECKPOINT \
#   --arch $ARCH \
#   --train-dir $TRAIN_DIR \
#   --test-dir $TEST_DIR \
#   --num-classes 10 \
#   --output submission_linear.csv \
#   --epochs 100 \
#   --lr 0.1

