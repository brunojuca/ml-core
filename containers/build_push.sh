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
#   GHCR_OWNER=myuser KEEP_UV_CACHE=1 bash containers/build_push.sh cu126   # keep downloaded wheels
#   GHCR_OWNER=myuser PLATFORM=linux/arm64 bash containers/build_push.sh cu130  # ARM nodes (GH200)
#
# PLATFORM (default: the build machine's architecture) selects the CPU architecture. linux/arm64 images get
# an `-arm64` tag suffix (e.g. cu130-arm64), so they never overwrite the x86 tags. On an x86
# machine an arm64 build runs under QEMU emulation (needs `docker run --privileged --rm
# tonistiigi/binfmt --install arm64` once) and is slow; the GitHub Actions workflow
# .github/workflows/base-image.yml builds it natively on an arm64 runner.
#
# Disk: a build that fails keeps its downloaded wheels in a BuildKit cache so a re-run resumes;
# a successful build empties that cache unless KEEP_UV_CACHE=1. Docker still keeps old layers
# and images; reclaim space with `docker builder prune` (build cache) and `docker image prune`.
#
# Each build is tagged twice: an immutable `<backend>-<ml-core version>-g<commit>` tag and the
# moving `<backend>` tag. Pull the immutable tag (or the printed digest) for runs you report.
# After a push, the digest is appended to containers/image_digests.tsv; commit that file.
# The build refuses a dirty working tree unless ALLOW_DIRTY=1, so every image maps to a commit.

set -euo pipefail

BACKEND="${1:-cu126}"
GHCR_OWNER="${GHCR_OWNER:?Set GHCR_OWNER (your GitHub username or org)}"
IMAGE_NAME="${IMAGE_NAME:-ml-base}"
TARGET="${TARGET:-runtime}"
PUSH="${PUSH:-1}"
PLATFORM="${PLATFORM:-}"
if [[ -z "$PLATFORM" && "$(uname -m)" == "aarch64" ]]; then
  PLATFORM=linux/arm64  # native ARM build machine: still tag it -arm64
fi
TAG_SUFFIX=""
case "$PLATFORM" in
  "" | linux/amd64) ;;
  linux/arm64)
    TAG_SUFFIX="-arm64"
    if [[ "${1:-cu126}" == "rocm" ]]; then
      echo "ROCm images are x86_64 only." >&2
      exit 1
    fi
    ;;
  *)
    echo "Unknown PLATFORM: $PLATFORM (expected: linux/amd64 | linux/arm64)" >&2
    exit 1
    ;;
esac
[[ "$TARGET" != "runtime" ]] && TAG_SUFFIX="${TAG_SUFFIX}-${TARGET}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REVISION="$(git -C "$REPO_ROOT" rev-parse --short=12 HEAD)"
if [[ -n "$(git -C "$REPO_ROOT" status --porcelain)" ]]; then
  if [[ "${ALLOW_DIRTY:-0}" != "1" ]]; then
    echo "Working tree is dirty; commit first (or set ALLOW_DIRTY=1 for a throwaway image)." >&2
    exit 1
  fi
  REVISION="${REVISION}-dirty"
fi
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$REPO_ROOT/pyproject.toml" | head -1)"
IMAGE_REPO="ghcr.io/${GHCR_OWNER}/${IMAGE_NAME}"
IMAGE="${IMAGE_REPO}:${BACKEND}${TAG_SUFFIX}"
IMMUTABLE="${IMAGE_REPO}:${BACKEND}${TAG_SUFFIX}-${VERSION}-g${REVISION}"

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
      --build-arg ROCM_VERSION=7.2  # lowest ROCm minor shipped by the locked torch (2.14)
    )
    ;;
  *)
    echo "Unknown backend: $BACKEND (expected: cu126 | cu130 | rocm | cpu)" >&2
    exit 1
    ;;
esac

PLATFORM_ARGS=()
[[ -n "$PLATFORM" ]] && PLATFORM_ARGS=(--platform "$PLATFORM")

docker build \
  "${PLATFORM_ARGS[@]}" \
  --target "$TARGET" \
  "${BUILD_ARGS[@]}" \
  --build-arg ML_CORE_REVISION="$REVISION" \
  --build-arg KEEP_UV_CACHE="${KEEP_UV_CACHE:-0}" \
  -t "$IMMUTABLE" \
  -t "$IMAGE" \
  -f "$REPO_ROOT/containers/Dockerfile" \
  "$REPO_ROOT"

if [[ "$PUSH" == "1" ]]; then
  echo "Pushing $IMMUTABLE and $IMAGE ..."
  docker push "$IMMUTABLE"
  docker push "$IMAGE"
  DIGEST="$(docker inspect --format '{{index .RepoDigests 0}}' "$IMMUTABLE")"
  printf '%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$IMMUTABLE" "$DIGEST" "$REVISION" \
    >> "$REPO_ROOT/containers/image_digests.tsv"
  echo "Digest: $DIGEST (appended to containers/image_digests.tsv)"
else
  echo "Built locally (PUSH=0): $IMMUTABLE, $IMAGE"
fi
