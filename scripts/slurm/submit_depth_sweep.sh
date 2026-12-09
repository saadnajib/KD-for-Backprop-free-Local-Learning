#!/usr/bin/env bash
# Number-of-blocks sweep that separates "more local blocks" from "a deeper network":
#   split  the SAME 8-layer VGG into K = 2, 4 blocks (layers_per_block = 4, 2); K = 8 is the existing k8_* runs
#   deep   a 16-layer VGG with one layer per block (K = 16)
# for the four baseline configs (e2e, e2e_kd, local, local_kd) x SEEDS. One sbatch job per run.
#
#   KD_CONTAINER=none bash scripts/slurm/submit_depth_sweep.sh
#   DRY_RUN=1 SEEDS="0" bash scripts/slurm/submit_depth_sweep.sh     # print only
#
# Results: runs/cifar10_vgg/<tag>_<config>/seed<k>/ ; table: python3 scripts/collect_results.py --runs runs
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
SEEDS="${SEEDS:-0 1 2}"
CKPT="${CKPT:-checkpoints/teacher_resnet50_cifar10.pt}"
CONFIGS=(e2e_baseline e2e_kd_logits local_baseline local_kd_logits)

W8="[64, 64, 128, 128, 256, 256, 512, 512]"
P8="[false, false, true, false, true, false, true, false]"
W16="[64, 64, 64, 64, 128, 128, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512]"
P16="[false, false, false, false, true, false, false, false, true, false, false, false, true, false, false, false]"
declare -A KWARGS=(
    [l8k2]="{widths: $W8, pool_after: $P8, layers_per_block: 4}"
    [l8k4]="{widths: $W8, pool_after: $P8, layers_per_block: 2}"
    [l16k16]="{widths: $W16, pool_after: $P16, layers_per_block: 1}"
)

n=0
for tag in l8k2 l8k4 l16k16; do
    for cfg in "${CONFIGS[@]}"; do
        for s in $SEEDS; do
            args=(--time=06:00:00 --job-name="kd-$tag" scripts/slurm/job.sbatch
                  python -m kdlocal.train --config "configs/$cfg.yaml" "seed=$s" "name=${tag}_$cfg"
                  "teacher.checkpoint=$CKPT" "student.kwargs=${KWARGS[$tag]}")
            if [[ -n "${DRY_RUN:-}" ]]; then printf '[dry-run] sbatch'; printf ' %q' "${args[@]}"; echo
            else sbatch "${args[@]}"; fi
            n=$((n + 1))
        done
    done
done
echo "$n jobs ($([[ -n "${DRY_RUN:-}" ]] && echo 'not ')submitted)"
