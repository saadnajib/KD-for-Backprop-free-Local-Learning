#!/usr/bin/env bash
# First baseline matrix, one command:
#   T  teacher (pretrained torchvision weights, fine-tuned)  scripts/train_teacher.py (only if the checkpoint is missing)
#   B1 e2e, labels only        configs/e2e_baseline.yaml
#   B2 e2e, teacher KD         configs/e2e_kd_logits.yaml
#   B4 local, labels only      configs/local_baseline.yaml
#   L1 local, teacher KD       configs/local_kd_logits.yaml
# then aggregates everything with scripts/collect_results.py.
#
#   DATASET=cifar100 SEEDS="0 1 2" EPOCHS=5 bash scripts/run_baselines.sh
#
# Environment: DATASET (cifar10), SEEDS ("0"), TEACHER (resnet50), EPOCHS (config default),
#              TEACHER_EPOCHS (15).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

DATASET="${DATASET:-cifar10}"
SEEDS="${SEEDS:-0}"
TEACHER="${TEACHER:-resnet50}"
EPOCHS="${EPOCHS:-}"
TEACHER_EPOCHS="${TEACHER_EPOCHS:-15}"
CKPT="checkpoints/teacher_${TEACHER}_${DATASET}.pt"
CONFIGS=(e2e_baseline e2e_kd_logits local_baseline local_kd_logits)

if [[ -f "$CKPT" ]]; then
    echo "[T] reusing teacher checkpoint $CKPT"
else
    echo "[T] training teacher $TEACHER on $DATASET -> $CKPT"
    python scripts/train_teacher.py --arch "$TEACHER" --source torchvision --weights DEFAULT \
        --dataset "$DATASET" --epochs "$TEACHER_EPOCHS" --amp --out checkpoints
fi

extra=()
if [[ -n "$EPOCHS" ]]; then extra+=("epochs=$EPOCHS"); fi

for seed in $SEEDS; do
    for cfg in "${CONFIGS[@]}"; do
        echo "[run] $cfg seed=$seed dataset=$DATASET"
        python -m kdlocal.train --config "configs/$cfg.yaml" \
            "seed=$seed" "data.name=$DATASET" "teacher.checkpoint=$CKPT" ${extra[@]+"${extra[@]}"}
    done
done

python scripts/collect_results.py --runs runs
