# syntax=docker/dockerfile:1
# Single multi-stage Dockerfile for ALL hardware backends (NVIDIA CUDA 12/13, AMD ROCm, CPU).
#
# Build ONE shared base image per hardware backend, push to private GHCR, pull as .sif on clusters,
# and layer thin editable project venvs (`setup_project_venv.sh`) on top — never build per-project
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

ARG BACKEND_FAMILY=cuda
ARG CUDA_BASE_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu22.04
ARG ROCM_BASE_IMAGE=rocm/pytorch:rocm6.3.3_ubuntu22.04_py3.10_pytorch_release_2.4.0

# ------------------------------------------------------------------------------
# Branch 1: NVIDIA CUDA or CPU base (installs PyTorch via uv extra in /opt/python)
# ------------------------------------------------------------------------------
FROM ${CUDA_BASE_IMAGE} AS base-cuda

ARG PYTHON_VERSION=3.12
ARG TORCH_EXTRA=cu126

# Keep uv and Python under world-readable /opt (never /root, which is 0700 under Singularity!).
ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_INSTALL_DIR=/opt/uv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH="/opt/ml/bin:/opt/uv:$PATH" \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/uv /opt/python /opt/ml/bin \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /opt/ml
COPY pyproject.toml README.md /opt/ml/
COPY src /opt/ml/src

# Install directly into /opt/python's site-packages so layered project venvs
# (`uv venv --system-site-packages`) inherit PyTorch & ml-core natively via sys.base_prefix.
RUN uv python install "${PYTHON_VERSION}" \
    && PY_BIN="$(uv python find "${PYTHON_VERSION}")" \
    && PY_BIN_DIR="$(dirname "$PY_BIN")" \
    && uv pip install --python "$PY_BIN" --system --break-system-packages \
        --torch-backend "${TORCH_EXTRA}" --no-cache ".[${TORCH_EXTRA}]" \
    && ln -sf "$PY_BIN" /opt/ml/bin/python3 \
    && ln -sf "$PY_BIN" /opt/ml/bin/python \
    && for cli in ml-train ml-eval ml-sync ml-pull; do \
         if [ -x "$PY_BIN_DIR/$cli" ]; then ln -sf "$PY_BIN_DIR/$cli" "/opt/ml/bin/$cli"; fi; \
       done \
    && chmod -R a+rX /opt/uv /opt/python /opt/ml

# ------------------------------------------------------------------------------
# Branch 2: AMD ROCm base (reuses ROCm PyTorch + RCCL from official base image)
# ------------------------------------------------------------------------------
FROM ${ROCM_BASE_IMAGE} AS base-rocm

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_INSTALL_DIR=/opt/uv \
    PATH="/opt/ml/bin:/opt/uv:$PATH" \
    MPLCONFIGDIR=/tmp/matplotlib \
    MIOPEN_USER_DB_PATH=/tmp/miopen-cache \
    MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/uv /opt/ml/bin \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /opt/ml
COPY pyproject.toml README.md /opt/ml/
COPY src /opt/ml/src

# Install ml-core + pure-Python deps directly into the image's ROCm Python so gfx942/MI300A
# PyTorch stays untouched and `uv venv --system-site-packages` sees everything natively.
RUN PY_BIN="$(command -v python3)" \
    && PY_BIN_DIR="$(dirname "$PY_BIN")" \
    && uv pip install --python "$PY_BIN" --system --break-system-packages --no-cache --no-deps . \
    && uv pip install --python "$PY_BIN" --system --break-system-packages --no-cache \
        hydra-core omegaconf lightning torchmetrics mlflow \
        pandas numpy matplotlib loguru python-dotenv pyyaml psutil tqdm typer \
    && ln -sf "$PY_BIN" /opt/ml/bin/python3 \
    && ln -sf "$PY_BIN" /opt/ml/bin/python \
    && for cli in ml-train ml-eval ml-sync ml-pull; do \
         if [ -x "$PY_BIN_DIR/$cli" ]; then ln -sf "$PY_BIN_DIR/$cli" "/opt/ml/bin/$cli"; fi; \
       done \
    && chmod -R a+rX /opt/uv /opt/ml

# ------------------------------------------------------------------------------
# Selected lean runtime target (shared across all projects!)
# ------------------------------------------------------------------------------
FROM base-${BACKEND_FAMILY} AS runtime

ENTRYPOINT []
CMD ["/opt/ml/bin/python3", "-c", "import torch; print(torch.__version__, 'cuda/rocm:', torch.cuda.is_available())"]

# ------------------------------------------------------------------------------
# Optional dev target (adds JupyterLab, pytest, ruff)
# ------------------------------------------------------------------------------
FROM runtime AS dev

RUN PY_BIN="$(readlink -f /opt/ml/bin/python3)" \
    && PY_BIN_DIR="$(dirname "$PY_BIN")" \
    && uv pip install --python "$PY_BIN" --system --break-system-packages --no-cache \
        ipykernel jupyterlab pytest ruff \
    && for cli in jupyter pytest ruff; do \
         if [ -x "$PY_BIN_DIR/$cli" ]; then ln -sf "$PY_BIN_DIR/$cli" "/opt/ml/bin/$cli"; fi; \
       done \
    && chmod -R a+rX /opt/ml
