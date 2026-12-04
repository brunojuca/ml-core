#!/usr/bin/env bash
# Submit (or dry-run) a Hydra Slurm sweep from a cluster login node WITHOUT needing Python
# installed on the login-node host OS.
#
# How it works:
#   1. Runs Hydra config validation + sbatch/commands rendering inside `<base.sif>`.
#   2. Hands the generated `submit.sbatch` path (and required host paths) back to the host.
#   3. Verifies container/bind paths exist on the host login node and runs host `sbatch`.
#
# Usage (from your project repo root on a cluster login node):
#   # Dry-run first (generates submit.sbatch & commands.sh without calling sbatch):
#   bash submit_slurm.sh ~/containers/ml-base-cu126.sif \
#     experiment=my_study model=model_a,model_b 'case=glob(*)' \
#     cluster=cluster_a hydra.launcher.dry_run=true
#
#   # Submit to Slurm (remove dry_run=true):
#   bash submit_slurm.sh ~/containers/ml-base-cu126.sif \
#     experiment=my_study model=model_a,model_b 'case=glob(*)' \
#     cluster=cluster_a
#
#   # Evaluate finished runs with the same cluster profile (one array line per run; runs
#   # already evaluated the same way are skipped unless --force). After `--`: ml-eval args.
#   bash submit_slurm.sh ~/containers/ml-base-cu126.sif --eval cluster=cluster_a \
#     -- runs/my_study --test -m configs/metrics/eval.yaml
#
# Without an ml-core checkout, copy it out of the image once and call it `ml-submit`:
#   singularity exec <base.sif> cat /opt/ml/containers/submit_slurm.sh > ~/bin/ml-submit

set -euo pipefail

SIF="${1:?Usage: submit_slurm.sh <base.sif> [--eval] [--] <args...>}"
shift
MODE=train
if [[ "${1:-}" == "--eval" ]]; then
  MODE=eval
  shift
elif [[ "${1:-}" == "--" ]]; then
  shift
fi

if [[ ! -f "$SIF" ]]; then
  echo "Error: Container .sif not found: $SIF" >&2
  exit 1
fi

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

if [[ -n "${ML_PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$ML_PYTHON_BIN"
elif [[ -x "$PWD/.venv-cluster/bin/python3" ]]; then
  PYTHON_BIN="$PWD/.venv-cluster/bin/python3"
else
  PYTHON_BIN="/opt/ml/bin/python3"
fi

RUNTIME="${SINGULARITY_BIN:-$(command -v apptainer || command -v singularity)}"
PARENT_DIR="$(cd .. && pwd)"
MARKER_FILE="$(mktemp "$PWD/.sbatch_emit.XXXXXX")"
trap 'rm -f "$MARKER_FILE"' EXIT

if [[ "$MODE" == "eval" ]]; then
  "$RUNTIME" exec -B "$PARENT_DIR" -B "$PWD" "$SIF" \
    "$PYTHON_BIN" -m ml_core.submit_eval --emit-sbatch-to "$MARKER_FILE" "$@"
else
  "$RUNTIME" exec -B "$PARENT_DIR" -B "$PWD" "$SIF" \
    "$PYTHON_BIN" -m ml_core.train -m "$@" "hydra.launcher.emit_sbatch_to=$MARKER_FILE"
fi

if [[ ! -s "$MARKER_FILE" ]]; then
  # dry_run=true leaves the marker file empty on purpose.
  exit 0
fi

mapfile -t LINES < "$MARKER_FILE"
SBATCH_SCRIPT="${LINES[0]}"

for ((i = 1; i < ${#LINES[@]}; i++)); do
  REQ_PATH="${LINES[$i]}"
  if [[ -n "$REQ_PATH" && ! -e "$REQ_PATH" ]]; then
    echo "Error: Required host path does not exist on login node: $REQ_PATH" >&2
    exit 1
  fi
done

echo "[submit_slurm] Submitting via host sbatch: $SBATCH_SCRIPT"
sbatch "$SBATCH_SCRIPT"
