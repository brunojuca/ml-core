#!/usr/bin/env bash
# Create a lightweight layered editable venv for a project ON TOP of a shared base .sif.
#
# - Inherits PyTorch + CUDA/ROCm + ml-core from the shared base .sif (`--system-site-packages`).
# - Installs the pure-Python third-party dependencies of your project (e.g., `tensorly`, `h5py`)
#   at the exact versions in the project's uv.lock (`uv export --frozen`, then `--no-deps`),
#   skipping torch/triton/CUDA wheels so the container's GPU-compiled PyTorch is NEVER overwritten.
#   Without a uv.lock (or with LOCKED=0) it falls back to resolving from pyproject.toml, which is
#   not reproducible and prints a warning.
# - Installs your project and any sibling co-developed repos as editable (`-e`), so `git pull` or
#   code edits take effect immediately with ZERO container rebuilds!
#
# Usage (from your project repo root on a cluster login node):
#   # Standalone project (uses ml-core baked into base .sif):
#   bash setup_project_venv.sh ~/containers/ml-base-cu130.sif .venv-cluster .
#
#   # Co-development across sibling repos:
#   bash ../ml-core/containers/setup_project_venv.sh \
#     ~/containers/ml-base-cu130.sif \
#     .venv-cluster \
#     . ../ml-core ../neuraloperator ../torchshearlet

set -euo pipefail

SIF="${1:?Usage: setup_project_venv.sh <base.sif> [venv_dir] [editable_paths...]}"
VENV_DIR="${2:-.venv-cluster}"
shift 2 || true
EDITABLE_PATHS=("$@")
if [[ ${#EDITABLE_PATHS[@]} -eq 0 ]]; then
  EDITABLE_PATHS=(".")
fi

if [[ ! -f "$SIF" ]]; then
  echo "Error: Container .sif not found: $SIF" >&2
  exit 1
fi

RUNTIME="${SINGULARITY_BIN:-$(command -v apptainer || command -v singularity)}"
PARENT_DIR="$(cd .. && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BINDS=(-B "$PARENT_DIR" -B "$PWD" -B "$SCRIPT_DIR")

OVERRIDES_FILE="$(mktemp "$PWD/.uv_overrides.XXXXXX")"
trap 'rm -f "$OVERRIDES_FILE"' EXIT
printf "torch ; sys_platform == 'never'\ntriton ; sys_platform == 'never'\n" > "$OVERRIDES_FILE"

echo "Creating layered venv '$VENV_DIR' on top of '$SIF'..."
"$RUNTIME" exec "${BINDS[@]}" "$SIF" \
  /opt/uv/uv venv --system-site-packages --python /opt/ml/bin/python3 "$VENV_DIR"

EDIT_ARGS=()
for p in "${EDITABLE_PATHS[@]}"; do
  EDIT_ARGS+=(-e "$p")
done

if [[ "${LOCKED:-1}" == "1" && -f "$PWD/uv.lock" ]]; then
  REQS_FILE="$PWD/$VENV_DIR/requirements.lock.txt"
  echo "Exporting pinned dependencies from $PWD/uv.lock (torch/triton/CUDA wheels skipped)..."
  "$RUNTIME" exec "${BINDS[@]}" "$SIF" env UV_BIN=/opt/uv/uv \
    bash "$SCRIPT_DIR/locked_requirements.sh" "$PWD" --skip-torch > "$REQS_FILE"
  echo "Installing $(wc -l < "$REQS_FILE") pinned packages and the editable project(s)..."
  "$RUNTIME" exec "${BINDS[@]}" "$SIF" env VIRTUAL_ENV="$PWD/$VENV_DIR" \
    /opt/uv/uv pip install --no-deps -r "$REQS_FILE"
  "$RUNTIME" exec "${BINDS[@]}" "$SIF" env VIRTUAL_ENV="$PWD/$VENV_DIR" \
    /opt/uv/uv pip install --no-deps "${EDIT_ARGS[@]}"
else
  echo "WARNING: no uv.lock (or LOCKED=0): resolving from pyproject.toml; versions are not pinned." >&2
  echo "Installing editable project(s) and pure-Python dependencies (preserving .sif PyTorch)..."
  "$RUNTIME" exec "${BINDS[@]}" "$SIF" env VIRTUAL_ENV="$PWD/$VENV_DIR" \
    /opt/uv/uv pip install --overrides "$OVERRIDES_FILE" "${EDIT_ARGS[@]}"
fi

echo "Verifying imports inside '$VENV_DIR'..."
"$RUNTIME" exec "${BINDS[@]}" "$SIF" "$PWD/$VENV_DIR/bin/python3" -c \
  "import torch, ml_core; print('OK -> torch:', torch.__version__, '| ml_core:', ml_core.__file__)"

echo "Done! Set python_bin: $PWD/$VENV_DIR/bin/python3 in your cluster YAML (or ML_PYTHON_BIN in .env)."
