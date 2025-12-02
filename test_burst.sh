#!/bin/bash
#SBATCH --job-name=test_burst
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=/scratch/%u/logs/test_burst-%j.out
#SBATCH --error=/scratch/%u/logs/test_burst-%j.err

echo "=== Testing burst node ==="
echo "Hostname: $(hostname)"
echo "PWD: $(pwd)"
echo "Home: $HOME"

echo ""
echo "=== Check /scratch ==="
ls -ld /scratch/$USER || echo "/scratch/$USER not accessible"

echo ""
echo "=== Check GPU ==="
nvidia-smi || echo "nvidia-smi failed"
