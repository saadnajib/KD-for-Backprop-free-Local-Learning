#!/usr/bin/env bash
# Submit the whole first baseline matrix from the login node, in the right order:
#   1. teacher (only if its checkpoint does not exist yet)
#   2. job array B1, B2, B4, L1 x seeds, which starts only after the teacher finished successfully
# Run from anywhere; jobs run from the repository root, logs go to logs/.
#
#   bash scripts/slurm/submit_all.sh
#   SEEDS="0 1 2 3 4" DATASET=cifar100 bash scripts/slurm/submit_all.sh
#   DRY_RUN=1 bash scripts/slurm/submit_all.sh          # print the sbatch commands, submit nothing
#
# Environment: DATASET (cifar10), SEEDS ("0 1 2"), TEACHER (resnet50), TEACHER_EPOCHS (15), EPOCHS (config
# default), and the KD_* variables of run_in_env.sh. Then watch with:  squeue -u $USER ;  tail -f logs/*.out
set -euo pipefail
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "warning: you are inside SLURM job $SLURM_JOB_ID; submit from the login node (exit the interactive shell first)" >&2
fi
cd "$(dirname "$0")/../.."
mkdir -p logs

DATASET="${DATASET:-cifar10}"
SEEDS="${SEEDS:-0 1 2}"
TEACHER="${TEACHER:-resnet50}"
TEACHER_EPOCHS="${TEACHER_EPOCHS:-15}"
CKPT="checkpoints/teacher_${TEACHER}_${DATASET}.pt"
read -r -a SEED_LIST <<< "$SEEDS"
N=$(( 4 * ${#SEED_LIST[@]} ))

submit() {  # prints the job id
    if [[ -n "${DRY_RUN:-}" ]]; then echo "[dry-run] sbatch $*" >&2; echo "DRYRUN$RANDOM"; return; fi
    sbatch --parsable "$@"
}

dep=()
if [[ -f "$CKPT" ]]; then
    echo "[teacher] reusing $CKPT"
else
    tj=$(submit --job-name=kd-teacher scripts/slurm/job.sbatch \
        python scripts/train_teacher.py --arch "$TEACHER" --source torchvision --weights DEFAULT \
        --dataset "$DATASET" --epochs "$TEACHER_EPOCHS" --lr 0.01 --amp --num-workers 8 --out checkpoints)
    echo "[teacher] job $tj -> $CKPT   (log: logs/kd-teacher-$tj.out)"
    dep=(--dependency="afterok:$tj")
fi

# sbatch passes the current environment to the job (default --export=ALL), so plain exports reach the tasks
export DATASET SEEDS TEACHER EPOCHS="${EPOCHS:-}"
aj=$(submit ${dep[@]+"${dep[@]}"} --array="0-$((N - 1))" scripts/slurm/baselines.sbatch)
echo "[students] array job $aj: $N tasks = 4 configs x seeds ($SEEDS)   (logs: logs/kd-baselines-${aj}_<i>.out)"
echo "when done:  python3 scripts/collect_results.py --runs runs --out docs/results.md"
