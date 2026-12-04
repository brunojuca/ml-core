#!/usr/bin/env bash
# Pull a shared base image from private GHCR into a Singularity/Apptainer .sif on a login node.
#
# Authenticate once on the login node (for private GHCR packages):
#   singularity registry login --username "$GHCR_USER" docker://ghcr.io
#
# Usage:
#   GHCR_OWNER=myuser bash containers/pull_sif.sh cu126 ~/containers/ml-base-cu126.sif
#   GHCR_OWNER=myuser bash containers/pull_sif.sh cu130 ~/containers/ml-base-cu130.sif
#   GHCR_OWNER=myuser bash containers/pull_sif.sh rocm ~/containers/ml-base-rocm.sif
#   # Reported runs: pull an immutable tag or a digest from containers/image_digests.tsv
#   GHCR_OWNER=myuser bash containers/pull_sif.sh cu130-0.1.0-g1a2b3c4d5e6f ~/containers/ml-base-cu130-g1a2b3c.sif
#   GHCR_OWNER=myuser bash containers/pull_sif.sh sha256:<digest> ~/containers/ml-base-cu130-<short>.sif

set -euo pipefail

TAG="${1:?Usage: pull_sif.sh <tag> [output.sif]}"
OUT_SIF="${2:-$HOME/containers/ml-base-${TAG}.sif}"
GHCR_OWNER="${GHCR_OWNER:?Set GHCR_OWNER (your GitHub username or org)}"
IMAGE_NAME="${IMAGE_NAME:-ml-base}"
RUNTIME="${SINGULARITY_BIN:-$(command -v apptainer || command -v singularity)}"

mkdir -p "$(dirname "$OUT_SIF")"
if [[ "$TAG" == sha256:* ]]; then
  REF="ghcr.io/${GHCR_OWNER}/${IMAGE_NAME}@${TAG}"
else
  REF="ghcr.io/${GHCR_OWNER}/${IMAGE_NAME}:${TAG}"
fi
echo "Pulling docker://${REF} -> ${OUT_SIF}"
"$RUNTIME" pull --force "$OUT_SIF" "docker://${REF}"
echo "Done: ${OUT_SIF}"
