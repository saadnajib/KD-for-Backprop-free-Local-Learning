#!/bin/bash
#SBATCH --partition=A100-40GB,A100-80GB,RTXA6000-AV,L40S-AV,A100-RP,A100-PCI,RTXA6000
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --job-name=kd-job
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Generic job: runs whatever command you give it, in the project environment (see run_in_env.sh).
# Submit from the repository root (logs/ must exist: mkdir -p logs). Examples:
#   sbatch --job-name=kd-teacher scripts/slurm/job.sbatch python scripts/train_teacher.py --arch resnet50 --dataset cifar10 --amp
#   sbatch --job-name=kd-l1 scripts/slurm/job.sbatch python -m kdlocal.train --config configs/local_kd_logits.yaml seed=1
#   sbatch --time=00:30:00 --job-name=kd-tests scripts/slurm/job.sbatch pytest -q
# Command-line options (--time, --partition, --mem, ...) override the #SBATCH lines above.
set -euo pipefail
exec "${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}/scripts/slurm/run_in_env.sh" "$@"
