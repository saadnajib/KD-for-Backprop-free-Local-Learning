#!/usr/bin/env bash
# The KD-signal grid agreed with the supervisor (meeting of Dec 2026):
#   student ResNet-18 (4 stages = 4 local blocks), teacher ResNet-50; CIFAR-10 and CIFAR-100
#   rows    : backprop (e2e) vs local learning
#   columns : no teacher | logits (KL) | features (FitNets) | logits+features | OFA | attention | LAKD-style (local only)
# Trains the dataset's teacher first if its checkpoint is missing (students wait for it).
#
#   KD_CONTAINER=none DATASET=cifar10  SEEDS="0" bash scripts/slurm/submit_grid.sh
#   KD_CONTAINER=none DATASET=cifar100 SEEDS="0" bash scripts/slurm/submit_grid.sh
#   EPOCHS=200 ...                                                    # results in runs_ep200/
#   DRY_RUN=1 ...                                                     # print only
# Table: python3 scripts/collect_results.py --runs runs   (sections "cifar10 / resnet K=4" etc.)
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
DATASET="${DATASET:-cifar10}"
SEEDS="${SEEDS:-0}"
STUDENT="${STUDENT:-resnet}"
EPOCHS="${EPOCHS:-100}"
# other epoch counts go to their own directory, so they never mix with (or get refused because of) the 100-epoch runs
if [[ "$EPOCHS" == 100 ]]; then OUT_DIR="${OUT_DIR:-runs}"; else OUT_DIR="${OUT_DIR:-runs_ep$EPOCHS}"; fi
CKPT="checkpoints/teacher_resnet50_${DATASET}.pt"
CONFIGS=(
    e2e_baseline        local_baseline
    e2e_kd_logits       local_kd_logits
    e2e_kd_features     local_kd_features
    e2e_kd_hints        local_kd_hints
    e2e_kd_ofa          local_kd_ofa
    e2e_kd_attention    local_kd_attention
                        local_kd_lakd_sdm
)

submit() {
    if [[ -n "${DRY_RUN:-}" ]]; then { printf '[dry-run] sbatch'; printf ' %q' "$@"; echo; } >&2; echo "DRY$RANDOM"; return; fi
    sbatch --parsable "$@"
}

dep=()
if [[ -f "$CKPT" ]]; then
    echo "[teacher] reusing $CKPT"
else
    tj=$(submit --time=12:00:00 --job-name="kd-teacher-$DATASET" scripts/slurm/job.sbatch \
        python scripts/train_teacher.py --arch resnet50 --source torchvision --weights DEFAULT \
        --dataset "$DATASET" --epochs 15 --lr 0.01 --amp --num-workers 8 --out checkpoints)
    echo "[teacher] job $tj -> $CKPT"
    dep=(--dependency="afterok:$tj")
fi

n=0
for cfg in "${CONFIGS[@]}"; do
    for s in $SEEDS; do
        need=()
        [[ "$cfg" == *_kd_* ]] && need=(${dep[@]+"${dep[@]}"})
        submit ${need[@]+"${need[@]}"} --time=08:00:00 --job-name="kd-grid-$DATASET" scripts/slurm/job.sbatch \
            python -m kdlocal.train --config "configs/$cfg.yaml" "seed=$s" "data.name=$DATASET" \
            "student.arch=$STUDENT" "epochs=$EPOCHS" "out_dir=$OUT_DIR" "teacher.checkpoint=$CKPT" >/dev/null
        n=$((n + 1))
    done
done
echo "[students] $n jobs for $DATASET (${#CONFIGS[@]} configs x seeds: $SEEDS), $EPOCHS epochs -> $OUT_DIR/$([[ -n "${DRY_RUN:-}" ]] && echo ' - dry run, nothing submitted')"
