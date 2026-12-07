#!/usr/bin/env bash
# Run one command for this project on the current SLURM allocation, the same way on every job:
#   inside the Ubuntu container (default, like the multi-hmr jobs) or directly on the node (KD_CONTAINER=none),
#   from the repository root, with the project's .venv activated.
#
#   scripts/slurm/run_in_env.sh python -m kdlocal.train --config configs/local_kd_logits.yaml
#
# Used by job.sbatch and baselines.sbatch; not meant to be submitted itself.
# Overrides (environment variables):
#   KD_REPO       repository root         (default: $SLURM_SUBMIT_DIR, i.e. where you ran sbatch)
#   KD_VENV       virtualenv              (default: $KD_REPO/.venv)
#   KD_CONTAINER  .sqsh image, or "none"  (default: /netscratch/$USER/ContainerImages/ubuntu+20.04_v4.sqsh)
#   KD_CACHE      torch / pretrained-weights cache (default: /netscratch/$USER/torch_cache)
set -euo pipefail
[[ $# -gt 0 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }

USER="${USER:-$(id -un)}"
REPO="${KD_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
VENV="${KD_VENV:-$REPO/.venv}"
CONTAINER="${KD_CONTAINER:-/netscratch/$USER/ContainerImages/ubuntu+20.04_v4.sqsh}"
CACHE="${KD_CACHE:-/netscratch/$USER/torch_cache}"

[[ -f "$VENV/bin/activate" ]] || { echo "error: no virtualenv at $VENV (see README: Setup)" >&2; exit 2; }

INNER="set -euo pipefail
cd $(printf '%q' "$REPO")
source $(printf '%q' "$VENV")/bin/activate
export PYTHONPATH=src PYTHONNOUSERSITE=1 TORCH_HOME=$(printf '%q' "$CACHE")
echo \"[env] host=\$(hostname) python=\$(command -v python) job=\${SLURM_JOB_ID:-none}\"
nvidia-smi -L 2>/dev/null || echo '[env] no GPU visible'
exec $(printf '%q ' "$@")"

if [[ "$CONTAINER" == none ]]; then
    exec bash -c "$INNER"
fi
[[ -f "$CONTAINER" ]] || { echo "error: container image $CONTAINER not found (set KD_CONTAINER, or KD_CONTAINER=none)" >&2; exit 2; }
MOUNTS="/netscratch:/netscratch,/home/$USER:/home/$USER,/dev/shm:/dev/shm"
[[ -d /fscratch ]] && MOUNTS="/fscratch:/fscratch,$MOUNTS"
# sbatch copies the submitting shell's environment into the job. If it was submitted from inside another
# allocation (e.g. an interactive `srun --pty bash`), that allocation's CPU binding leaks in and srun fails with
# "CPU binding outside of job step allocation". Drop it and let this step use the job's own CPUs.
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE SLURM_CPUS_PER_TASK_STEP 2>/dev/null || true
exec srun -K --cpu-bind=none --gpus="${SLURM_GPUS_ON_NODE:-1}" \
    --container-image="$CONTAINER" \
    --container-mounts="$MOUNTS" \
    --container-workdir="$REPO" \
    bash -c "$INNER"
