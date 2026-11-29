#!/bin/bash
# E8 full experiment (3 seeds x 5 folds) + OOF aggregation on one GPU.
#
# Submit FROM THE PROJECT ROOT (the log directory must exist first; SLURM won't create it):
#   cd <project-root> && mkdir -p outputs/models/E8_cnn14 \
#     && E8_ENV_DIR=/path/to/conda/envs/<env-name> sbatch scripts/submit_e8.slurm
# (sbatch exports the submitting shell's environment by default, so E8_ENV_DIR reaches the job.)
#
# Safe to resubmit after a timeout/crash/kill: finished runs are skipped (done.json) and an
# interrupted run resumes from its last atomic checkpoint (last.pt, written after every epoch),
# so at most one epoch of work is lost. Resubmit with the same command.
#
#SBATCH --job-name=e8_cnn14
#SBATCH --partition=MGPU-TC2
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:30:00
#SBATCH --output=outputs/models/E8_cnn14/slurm-%j.out
#SBATCH --error=outputs/models/E8_cnn14/slurm-%j.err

set -euo pipefail

# Path to the conda environment with the E8 dependencies (torch, numpy, pandas, ...).
# Required: set it when submitting, e.g. E8_ENV_DIR=/path/to/conda/envs/<env-name> sbatch ...
ENV_DIR="${E8_ENV_DIR:?set E8_ENV_DIR to the conda environment directory, e.g. /path/to/conda/envs/<env-name>}"
RUN_ROOT=outputs/models/E8_cnn14
NUM_WORKERS=4

log() { echo "[$(date '+%F %T')] $*"; }

# ---------------------------------------------------------------- locate project
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f configs/e8_cnn.yaml || ! -f scripts/run_e8_cnn.py ]]; then
    log "ERROR: submit from the project root (~/obscura); cwd is $PWD"
    exit 2
fi
mkdir -p "$RUN_ROOT"

# one job at a time per run_root (two jobs would write the same checkpoints)
if command -v flock >/dev/null 2>&1; then
    exec 9>"$RUN_ROOT/.job.lock"
    if ! flock -n 9; then
        log "ERROR: another E8 job holds $RUN_ROOT/.job.lock"
        exit 3
    fi
else
    log "WARNING: flock not available; not guarding against concurrent E8 jobs"
fi

# ---------------------------------------------------------------- environment
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$ENV_DIR"
else
    export PATH="$ENV_DIR/bin:$PATH"   # conda not on PATH in batch shells: use the env directly
fi
PY="$(command -v python)"
if [[ "$PY" != "$ENV_DIR/bin/python" ]]; then
    log "ERROR: python is $PY, expected $ENV_DIR/bin/python"
    exit 4
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4               # main-process CPU threads; loader workers are separate
export CUBLAS_WORKSPACE_CONFIG=:4096:8 # deterministic cuBLAS (also set in the script)

log "job ${SLURM_JOB_ID:-local} on $(hostname) partition ${SLURM_JOB_PARTITION:-?}"
log "python $PY ; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# ---------------------------------------------------------------- pre-flight (fails fast)
log "pre-flight: scripts/check_e8_env.py"
python scripts/check_e8_env.py --decode-n 20 --write

# ---------------------------------------------------------------- training (15 runs)
log "training: 3 seeds x 5 folds, num_workers=$NUM_WORKERS (resume is automatic)"
set +e
python scripts/run_e8_cnn.py --device cuda --num-workers "$NUM_WORKERS"
train_rc=$?
set -e
if [[ $train_rc -ne 0 ]]; then
    log "ERROR: training failed (exit $train_rc); aggregation skipped"
    exit "$train_rc"
fi

n_done=$(find "$RUN_ROOT" -mindepth 2 -maxdepth 2 -name done.json | wc -l)
log "completed runs: $n_done / 15"
if [[ "$n_done" -ne 15 ]]; then
    log "ERROR: expected 15 completed runs; aggregation skipped"
    exit 5
fi

# ---------------------------------------------------------------- aggregation
log "aggregation: OOF predictions + per-target RMSE / MCRMSE"
set +e
python scripts/run_e8_cnn.py --aggregate --num-workers "$NUM_WORKERS"
agg_rc=$?
set -e
if [[ $agg_rc -ne 0 ]]; then
    log "ERROR: aggregation failed (exit $agg_rc)"
    exit "$agg_rc"
fi

log "SUCCESS: outputs/oof/E8_cnn14_cv1_oof.parquet, reports/cv/E8_cnn14_cv1_*.csv"
