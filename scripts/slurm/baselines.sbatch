#!/usr/bin/env bash
# =====================================================================================
# TEMPLATE -- the cluster's scheduler configuration (partitions, accounts, GPU syntax,
# modules / conda, limits) is NOT known yet. Every line marked PLACEHOLDER must be
# adapted before the first submission. Nothing here has been tested on a real cluster.
# =====================================================================================
# SLURM job array for the baseline matrix B1, B2, B4, L1 (see scripts/run_baselines.sh):
# one array task per (config, seed).
#
# Index mapping (deterministic):  config = CONFIGS[id % 4],  seed = SEEDS[id / 4]
#   with CONFIGS = (e2e_baseline e2e_kd_logits local_baseline local_kd_logits)
#   and the default SEEDS="0 1 2" -> 12 tasks, --array=0-11.
#   The array size must be 4 * (number of seeds) - 1 at most; out-of-range ids fail.
#
# The teacher is NOT trained inside the array tasks. Train it once beforehand:
#   PYTHONPATH=src python scripts/train_teacher.py --arch resnet50 --source torchvision \
#       --weights DEFAULT --dataset cifar10 --epochs 15 --amp
# The *_kd tasks fail fast if checkpoints/teacher_${TEACHER}_${DATASET}.pt is missing.
#
# Submit from the repository root (the job cds to $SLURM_SUBMIT_DIR):
#   sbatch scripts/slurm/baselines.sbatch
#   sbatch --array=0-3 --export=ALL,SEEDS=0,DATASET=cifar100 scripts/slurm/baselines.sbatch
# Afterwards: python scripts/collect_results.py --runs runs
#
#SBATCH --job-name=kdlocal-baselines
#SBATCH --array=0-11
#SBATCH --partition=PLACEHOLDER_PARTITION
##SBATCH --account=PLACEHOLDER_ACCOUNT            # PLACEHOLDER: remove one '#' if the cluster needs an account
#SBATCH --gres=gpu:1                              # PLACEHOLDER: GPU request syntax is site-specific
#SBATCH --cpus-per-task=4                         # PLACEHOLDER: matches data.num_workers=4
#SBATCH --mem=16G                                 # PLACEHOLDER
#SBATCH --time=12:00:00                           # PLACEHOLDER
#SBATCH --output=slurm-%x-%A_%a.out
##SBATCH --mail-type=END,FAIL                     # PLACEHOLDER: remove one '#' to enable mail
##SBATCH --mail-user=PLACEHOLDER_EMAIL
set -euo pipefail

# --- environment activation: PLACEHOLDER, uncomment / replace for the cluster ---
# module load PLACEHOLDER_PYTHON_MODULE PLACEHOLDER_CUDA_MODULE
# source PLACEHOLDER_CONDA_ROOT/etc/profile.d/conda.sh && conda activate PLACEHOLDER_ENV
# ---------------------------------------------------------------------------------

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

DATASET="${DATASET:-cifar10}"
TEACHER="${TEACHER:-resnet50}"
EPOCHS="${EPOCHS:-}"
read -r -a SEED_LIST <<< "${SEEDS:-0 1 2}"
CONFIGS=(e2e_baseline e2e_kd_logits local_baseline local_kd_logits)
CKPT="checkpoints/teacher_${TEACHER}_${DATASET}.pt"

ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set (submit with sbatch, or export it to test one task)}"
N=$(( ${#CONFIGS[@]} * ${#SEED_LIST[@]} ))
if (( ID < 0 || ID >= N )); then
    echo "error: array index $ID out of range: ${#CONFIGS[@]} configs x ${#SEED_LIST[@]} seeds = $N tasks (use --array=0-$((N - 1)))" >&2
    exit 2
fi
CFG="${CONFIGS[ID % ${#CONFIGS[@]}]}"
SEED="${SEED_LIST[ID / ${#CONFIGS[@]}]}"
echo "array task $ID -> config=$CFG seed=$SEED dataset=$DATASET"

if [[ "$CFG" == *_kd* && ! -f "$CKPT" ]]; then
    echo "error: teacher checkpoint $CKPT not found. Train it once before submitting the array:" >&2
    echo "  PYTHONPATH=src python scripts/train_teacher.py --arch $TEACHER --source torchvision --weights DEFAULT --dataset $DATASET --amp" >&2
    exit 3
fi

extra=()
if [[ -n "$EPOCHS" ]]; then extra+=("epochs=$EPOCHS"); fi
python -m kdlocal.train --config "configs/$CFG.yaml" \
    "seed=$SEED" "data.name=$DATASET" "teacher.checkpoint=$CKPT" ${extra[@]+"${extra[@]}"}
