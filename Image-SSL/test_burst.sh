#!/bin/bash
#SBATCH --job-name=test
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=test_burst-%j.out
#SBATCH --error=test_burst-%j.err

echo "=== Testing burst node ==="
echo "Hostname: $(hostname)"
echo "Current dir: $(pwd)"
echo "Home dir: $HOME"

echo ""
echo "=== Checking /scratch ==="
ls -ld /scratch/yj3076/ || echo "/scratch not accessible!"

echo ""
echo "=== Checking conda ==="
which conda || echo "Conda not found!"
ls -ld /scratch/yj3076/miniconda3 || echo "Miniconda not accessible!"

echo ""
echo "=== Checking GPU ==="
nvidia-smi || echo "nvidia-smi failed!"

echo ""
echo "=== Environment ==="
env | grep -i scratch
