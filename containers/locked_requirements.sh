#!/usr/bin/env bash
# Print a fully pinned requirements list (one `name==version ; marker` per line)
# exported from a project's uv.lock, for `uv pip install --no-deps -r`.
#
# Usage: locked_requirements.sh <project_dir> [--extra NAME] [--skip-torch]
#   --extra NAME   lock extra to export (e.g. cu126, cu130, cpu)
#   --skip-torch   drop torch, triton and NVIDIA CUDA wheels (not nvidia-ml-py), for images whose
#                  PyTorch comes from the base image (ROCm) or a shared .sif
#
# Editable path dependencies (`-e ../sibling`) and the project itself are
# dropped; install those separately with `uv pip install --no-deps -e`.
# Needs uv on PATH (or UV_BIN) and a uv.lock that matches pyproject.toml.

set -euo pipefail

PROJECT_DIR="${1:?Usage: locked_requirements.sh <project_dir> [--extra NAME] [--skip-torch]}"
shift
EXTRA_ARGS=()
SKIP_TORCH=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --extra) EXTRA_ARGS+=(--extra "$2"); shift 2 ;;
    --skip-torch) SKIP_TORCH=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

UV="${UV_BIN:-uv}"
if [[ ! -f "$PROJECT_DIR/uv.lock" ]]; then
  echo "No uv.lock in $PROJECT_DIR" >&2
  exit 1
fi

# --frozen: use the lock as is and fail if it cannot be read; never re-resolve.
"$UV" export --project "$PROJECT_DIR" --frozen --no-dev --no-emit-project \
  --no-hashes --no-header --no-annotate "${EXTRA_ARGS[@]}" \
  | grep -vE '^\s*(#|$|-e )' \
  | { if [[ "$SKIP_TORCH" == "1" ]]; then
        grep -viE '^(torch|triton|pytorch-triton[a-z-]*|cuda-[a-z0-9-]+)==' \
          | grep -viE '^nvidia-(cublas|cuda|cudnn|cufft|cufile|curand|cusolver|cusparse|cusparselt|nccl|nvjitlink|nvshmem|nvtx)[a-z0-9-]*==' \
          || true
      else
        cat
      fi; }
