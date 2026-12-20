# syntax=docker/dockerfile:1
# Single multi-stage Dockerfile for ALL hardware backends (NVIDIA CUDA 12/13, AMD ROCm, CPU).
#
# Build ONE shared base image per hardware backend, push to private GHCR, pull as .sif on clusters,
# and layer thin editable project venvs (`cluster_setup.sh`) on top — never build per-project
# containers for pure-Python research repos!
#
# Examples:
#   # NVIDIA CUDA 12.6
#   docker build --target runtime --build-arg BACKEND_FAMILY=cuda \
#     --build-arg CUDA_BASE_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu22.04 \
#     --build-arg TORCH_EXTRA=cu126 -t ghcr.io/<owner>/ml-base:cu126 -f containers/Dockerfile .
#
#   # NVIDIA CUDA 13.0
#   docker build --target runtime --build-arg BACKEND_FAMILY=cuda \
#     --build-arg CUDA_BASE_IMAGE=nvidia/cuda:13.0.0-runtime-ubuntu22.04 \
#     --build-arg TORCH_EXTRA=cu130 -t ghcr.io/<owner>/ml-base:cu130 -f containers/Dockerfile .
#
#   # AMD ROCm (e.g., Instinct MI300A / gfx942)
#   docker build --target runtime --build-arg BACKEND_FAMILY=rocm \
#     -t ghcr.io/<owner>/ml-base:rocm -f containers/Dockerfile .
#
#   # Optional dev image (adds JupyterLab, pytest, ruff)
#   docker build --target dev --build-arg BACKEND_FAMILY=cuda --build-arg TORCH_EXTRA=cu126 \
#     -t ghcr.io/<owner>/ml-base:cu126-dev -f containers/Dockerfile .

#
# Reproducibility: every package except the base image's own comes from ml-core's uv.lock
# (exported with containers/locked_requirements.sh and installed with --no-deps), uv itself is
# pinned with UV_VERSION, and build_push.sh tags each image with the ml-core commit and records
# its digest. /opt/ml/IMAGE_INFO.json inside the image names the commit and lock it was built from.
#
# Downloads (about 3 GB of CUDA wheels) go through a BuildKit cache mount, so a build that fails
# halfway reuses what it already downloaded when you run it again. The cache is never part of the
# image, and a successful build empties it (deleting what is inside the mount; `uv cache clean`
# fails there because it cannot remove the mount point itself) so it does not fill the build host's
# disk; pass --build-arg KEEP_UV_CACHE=1 (build_push.sh: KEEP_UV_CACHE=1) to keep it for faster
# repeated builds, and `docker builder prune` to drop it later. uv waits up to 300 s per read and
# retries 8 times (UV_HTTP_TIMEOUT, UV_HTTP_RETRIES).
#
# The helper scripts (containers/*.sh) are copied to /opt/ml/containers/, so a project can use them
# without cloning ml-core on the cluster, e.g.
#   singularity exec ml-base.sif cat /opt/ml/containers/submit_slurm.sh > ~/bin/ml-submit

ARG BACKEND_FAMILY=cuda
ARG UV_VERSION=0.11.32
ARG ML_CORE_REVISION=unknown
# CUDA backends use the LOWEST minor that the locked torch ships for each major, so the images
# run on the oldest drivers possible: cu126 (CUDA 12.6) and cu130 (CUDA 13.0) for torch 2.14.
# torch 2.14 is the last release with CUDA 12 wheels; 2.15 ships only CUDA 13.2+. The cu126
# extra therefore cannot move past torch 2.14, and the build checks torch.version.cuda.
ARG CUDA_BASE_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu22.04
ARG ROCM_OS_IMAGE=ubuntu:22.04

# ------------------------------------------------------------------------------
# Branch 1: NVIDIA CUDA or CPU base (installs PyTorch via uv extra in /opt/python)
# ------------------------------------------------------------------------------
FROM ${CUDA_BASE_IMAGE} AS base-cuda

ARG PYTHON_VERSION=3.12
ARG TORCH_EXTRA=cu126
ARG UV_VERSION
ARG ML_CORE_REVISION
ARG KEEP_UV_CACHE=0

# Keep uv and Python under world-readable /opt (never /root, which is 0700 under Singularity!).
ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_HTTP_RETRIES=8 \
    UV_INSTALL_DIR=/opt/uv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH="/opt/ml/bin:/opt/uv:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git openssh-client libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/uv /opt/python /opt/ml/bin \
    && curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh

WORKDIR /opt/ml
COPY pyproject.toml uv.lock README.md /opt/ml/
COPY containers/*.sh /opt/ml/containers/
COPY src /opt/ml/src

# Install directly into /opt/python's site-packages so layered project venvs
# (`uv venv --system-site-packages`) inherit PyTorch & ml-core natively via sys.base_prefix.
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv python install "${PYTHON_VERSION}" \
    && PY_BIN="$(uv python find "${PYTHON_VERSION}")" \
    && PY_BIN_DIR="$(dirname "$PY_BIN")" \
    && bash /opt/ml/containers/locked_requirements.sh /opt/ml --extra "${TORCH_EXTRA}" \
        > /opt/ml/requirements.lock.txt \
    && uv pip install --python "$PY_BIN" --system --break-system-packages --no-deps \
        --extra-index-url "https://download.pytorch.org/whl/${TORCH_EXTRA}" \
        --index-strategy unsafe-best-match -r /opt/ml/requirements.lock.txt \
    && uv pip install --python "$PY_BIN" --system --break-system-packages --no-deps . \
    && "$PY_BIN" -c "import sys, torch; want = '${TORCH_EXTRA}'; got = torch.version.cuda or 'cpu'; \
exp = 'cpu' if want == 'cpu' else want[2:-1] + '.' + want[-1]; \
sys.exit(0 if got == exp else f'torch {torch.__version__} is built for CUDA {got}, expected {exp}')" \
    && printf '{"ml_core_revision": "%s", "backend": "%s", "uv_lock_sha256": "%s"}\n' \
        "${ML_CORE_REVISION}" "${TORCH_EXTRA}" "$(sha256sum /opt/ml/uv.lock | cut -d' ' -f1)" \
        > /opt/ml/IMAGE_INFO.json \
    && ln -sf "$PY_BIN" /opt/ml/bin/python3 \
    && ln -sf "$PY_BIN" /opt/ml/bin/python \
    && for cli in ml-train ml-eval ml-sync ml-pull; do \
         if [ -x "$PY_BIN_DIR/$cli" ]; then ln -sf "$PY_BIN_DIR/$cli" "/opt/ml/bin/$cli"; fi; \
       done \
    && if [ "${KEEP_UV_CACHE}" != "1" ]; then find /root/.cache/uv -mindepth 1 -delete; fi \
    && chmod -R a+rX /opt/uv /opt/python /opt/ml

# ------------------------------------------------------------------------------
# Branch 2: AMD ROCm (PyTorch ROCm wheel, which bundles the ROCm user-space libraries)
# ------------------------------------------------------------------------------
# ROCm uses the LOWEST ROCm minor that the locked torch ships: torch 2.14 publishes ROCm 7.2
# and 7.14 wheels, so ROCM_VERSION=7.2. torch is the same version as in the CUDA images (read
# from uv.lock); everything else is the locked closure. The cluster needs an amdgpu kernel
# driver that supports ROCm 7.2.
FROM ${ROCM_OS_IMAGE} AS base-rocm

ARG PYTHON_VERSION=3.12
ARG ROCM_VERSION=7.2
ARG UV_VERSION
ARG ML_CORE_REVISION
ARG KEEP_UV_CACHE=0

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_HTTP_RETRIES=8 \
    UV_INSTALL_DIR=/opt/uv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH="/opt/ml/bin:/opt/uv:$PATH" \
    MIOPEN_USER_DB_PATH=/tmp/miopen-cache \
    MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git openssh-client libglib2.0-0 libnuma1 libdrm2 libelf1 libatomic1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/uv /opt/python /opt/ml/bin \
    && curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh

WORKDIR /opt/ml
COPY pyproject.toml uv.lock README.md /opt/ml/
COPY containers/*.sh /opt/ml/containers/
COPY src /opt/ml/src

# 1) Locked closure without torch/triton/CUDA wheels ("cpu" extra: its torch pulls no CUDA
#    wheels). 2) torch==<locked version>+rocm<ROCM_VERSION> from the PyTorch ROCm index, with
#    the locked list as constraints, so only pytorch-triton-rocm (pinned exactly by torch) is
#    resolved. 3) ml-core itself. 4) Check that torch is a ROCm build of the expected version.
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv python install "${PYTHON_VERSION}" \
    && PY_BIN="$(uv python find "${PYTHON_VERSION}")" \
    && PY_BIN_DIR="$(dirname "$PY_BIN")" \
    && bash /opt/ml/containers/locked_requirements.sh /opt/ml --extra cpu --skip-torch \
        > /opt/ml/requirements.lock.txt \
    && uv pip install --python "$PY_BIN" --system --break-system-packages --no-deps \
        -r /opt/ml/requirements.lock.txt \
    && TORCH_VERSION="$(bash /opt/ml/containers/locked_requirements.sh /opt/ml --extra cu126 \
        | sed -n 's/^torch==\([0-9.]*\)+cu126.*/\1/p' | head -1)" \
    && test -n "$TORCH_VERSION" \
    && uv pip install --python "$PY_BIN" --system --break-system-packages \
        --index-url "https://download.pytorch.org/whl/rocm${ROCM_VERSION}" \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
        -c /opt/ml/requirements.lock.txt "torch==${TORCH_VERSION}+rocm${ROCM_VERSION}" \
    && uv pip install --python "$PY_BIN" --system --break-system-packages --no-deps . \
    && "$PY_BIN" -c "import sys, torch; hip = getattr(torch.version, 'hip', None) or ''; \
sys.exit(0 if hip.startswith('${ROCM_VERSION}') else f'torch {torch.__version__} has HIP {hip!r}, expected ${ROCM_VERSION}')" \
    && printf '{"ml_core_revision": "%s", "backend": "rocm%s", "torch": "%s", "uv_lock_sha256": "%s"}\n' \
        "${ML_CORE_REVISION}" "${ROCM_VERSION}" "${TORCH_VERSION}" \
        "$(sha256sum /opt/ml/uv.lock | cut -d' ' -f1)" > /opt/ml/IMAGE_INFO.json \
    && ln -sf "$PY_BIN" /opt/ml/bin/python3 \
    && ln -sf "$PY_BIN" /opt/ml/bin/python \
    && for cli in ml-train ml-eval ml-sync ml-pull; do \
         if [ -x "$PY_BIN_DIR/$cli" ]; then ln -sf "$PY_BIN_DIR/$cli" "/opt/ml/bin/$cli"; fi; \
       done \
    && if [ "${KEEP_UV_CACHE}" != "1" ]; then find /root/.cache/uv -mindepth 1 -delete; fi \
    && chmod -R a+rX /opt/uv /opt/python /opt/ml

# ------------------------------------------------------------------------------
# Selected lean runtime target (shared across all projects!)
# ------------------------------------------------------------------------------
FROM base-${BACKEND_FAMILY} AS runtime

ARG ML_CORE_REVISION
LABEL org.opencontainers.image.revision="${ML_CORE_REVISION}" \
      org.opencontainers.image.source="https://github.com/brunojuca/ml-core"

ENTRYPOINT []
CMD ["/opt/ml/bin/python3", "-c", "import torch; print(torch.__version__, 'cuda/rocm:', torch.cuda.is_available())"]

# ------------------------------------------------------------------------------
# Optional dev target (adds JupyterLab, pytest, ruff)
# ------------------------------------------------------------------------------
FROM runtime AS dev

ARG KEEP_UV_CACHE=0

RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    PY_BIN="$(readlink -f /opt/ml/bin/python3)" \
    && PY_BIN_DIR="$(dirname "$PY_BIN")" \
    && bash /opt/ml/containers/locked_requirements.sh /opt/ml --extra dev --skip-torch \
        > /opt/ml/requirements-dev.lock.txt \
    && uv pip install --python "$PY_BIN" --system --break-system-packages --no-deps \
        -r /opt/ml/requirements-dev.lock.txt \
    && for cli in jupyter pytest ruff; do \
         if [ -x "$PY_BIN_DIR/$cli" ]; then ln -sf "$PY_BIN_DIR/$cli" "/opt/ml/bin/$cli"; fi; \
       done \
    && if [ "${KEEP_UV_CACHE}" != "1" ]; then find /root/.cache/uv -mindepth 1 -delete; fi \
    && chmod -R a+rX /opt/ml
