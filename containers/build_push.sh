#!/usr/bin/env bash
# Build and push shared base images (one per hardware backend) to private GHCR.
#
# Prerequisites (once):
#   echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin
#
# Usage:
#   GHCR_OWNER=myuser bash containers/build_push.sh cu126
#   GHCR_OWNER=myuser bash containers/build_push.sh cu130
#   GHCR_OWNER=myuser bash containers/build_push.sh rocm
#   GHCR_OWNER=myuser TARGET=dev bash containers/build_push.sh cu126
#   GHCR_OWNER=myuser PUSH=0 bash containers/build_push.sh cu126   # build locally only

set -euo pipefail

BACKEND="${1:-cu126}"
GHCR_OWNER="${GHCR_OWNER:?Set GHCR_OWNER (your GitHub username or org)}"
IMAGE_NAME="${IMAGE_NAME:-ml-base}"
TARGET="${TARGET:-runtime}"
PUSH="${PUSH:-1}"
TAG_SUFFIX=""
[[ "$TARGET" != "runtime" ]] && TAG_SUFFIX="-${TARGET}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="ghcr.io/${GHCR_OWNER}/${IMAGE_NAME}:${BACKEND}${TAG_SUFFIX}"

case "$BACKEND" in
  cu126)
    BUILD_ARGS=(
      --build-arg BACKEND_FAMILY=cuda
      --build-arg CUDA_BASE_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu22.04
      --build-arg TORCH_EXTRA=cu126
    )
    ;;
  cu130)
    BUILD_ARGS=(
      --build-arg BACKEND_FAMILY=cuda
      --build-arg CUDA_BASE_IMAGE=nvidia/cuda:13.0.0-runtime-ubuntu22.04
      --build-arg TORCH_EXTRA=cu130
    )
    ;;
  cpu)
    BUILD_ARGS=(
      --build-arg BACKEND_FAMILY=cuda
      --build-arg CUDA_BASE_IMAGE=ubuntu:22.04
      --build-arg TORCH_EXTRA=cpu
    )
    ;;
  rocm)
    BUILD_ARGS=(
      --build-arg BACKEND_FAMILY=rocm
    )
    ;;
  *)
    echo "Unknown backend: $BACKEND (expected: cu126 | cu130 | rocm | cpu)" >&2
    exit 1
    ;;
esac

docker build \
  --target "$TARGET" \
  "${BUILD_ARGS[@]}" \
  -t "$IMAGE" \
  -f "$REPO_ROOT/containers/Dockerfile" \
  "$REPO_ROOT"

if [[ "$PUSH" == "1" ]]; then
  echo "Pushing $IMAGE ..."
  docker push "$IMAGE"
else
  echo "Built locally (PUSH=0): $IMAGE"
fi
