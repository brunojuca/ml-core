# Environments, Shared Containers & Layered Project Venvs

## 1. Local Development (`uv`)

Install `ml-core` (or a project repo depending on it) with the backend matching your local machine:

```bash
uv sync --extra cpu --extra dev      # CPU-only laptop
uv sync --extra cu126 --extra dev    # Local NVIDIA GPU (CUDA 12.6)
uv sync --extra cu130 --extra dev    # Local NVIDIA GPU (CUDA 13.0)
```

---

## 2. Container Strategy: 3 Shared Base `.sif` Images Across ALL Projects

Do **not** build a separate 8 GB container for every research repo. Instead:

1. Build **one shared base image per hardware backend** from `ml-core`'s single unified [Dockerfile](../containers/Dockerfile) (`cu126`, `cu130`, `rocm`) and push to private **GHCR**.
2. Pull the matching `.sif` once onto each cluster (`~/containers/ml-base-<backend>.sif`).
3. Inside each project repo on the cluster, run [setup_project_venv.sh](../containers/setup_project_venv.sh) once to create a lightweight **layered editable venv** (`.venv-cluster`) on top of the shared `.sif`.

### Why This Solves Both Container Sprawl and Local Iteration
- PyTorch, CUDA/ROCm, Lightning, Hydra, and MLflow live inside the read-only base `.sif` under `/opt` (world-readable for non-root Singularity users, rebuilt only when upgrading PyTorch/CUDA/ROCm).
- `setup_project_venv.sh` installs your project's pure-Python dependencies (e.g., `tensorly`, `h5py`) into `.venv-cluster` at the exact versions in the project's `uv.lock` (`--no-deps`), skipping `torch`/`triton`/CUDA wheels so the `.sif`'s CUDA/ROCm PyTorch is never touched. Without a `uv.lock` (or with `LOCKED=0`) it falls back to resolving from `pyproject.toml` and warns that versions are not pinned.
- Your project repos (`ml-sno`, `ml-core`, `neuraloperator`, `torchshearlet`) are installed as **editable (`-e`)** packages inside `.venv-cluster` — whenever you edit or `git pull` any of them on the cluster, **Python picks up your changes immediately with zero container rebuilds**.

---

## 3. Building & Pushing Base Images to Private GHCR

Login once with a GitHub PAT (`write:packages`, `read:packages`):

```bash
echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin
```

Build and push the 3 shared base images from `ml-core`:

```bash
GHCR_OWNER=<your-github-user> bash containers/build_push.sh cu126   # NVIDIA CUDA 12.6
GHCR_OWNER=<your-github-user> bash containers/build_push.sh cu130   # NVIDIA CUDA 13.0
GHCR_OWNER=<your-github-user> bash containers/build_push.sh rocm    # AMD ROCm (e.g., Instinct MI300A / gfx942)
```

How the images stay reproducible:

- **Locked packages.** Every Python package is installed from `ml-core`'s `uv.lock` ([locked_requirements.sh](../containers/locked_requirements.sh) exports it; installs use `--no-deps`). CUDA images take torch from the lock (`torch==<v>+cu126`). The ROCm image installs the same torch version as a ROCm wheel (`torch==<v>+rocm7.2`), with the locked list as constraints. Update versions with `uv lock --upgrade`, commit, then rebuild.
- **Pinned uv.** `UV_VERSION` in the Dockerfile.
- **Immutable tags.** Each build is tagged `<backend>-<ml-core version>-g<commit>` as well as the moving `<backend>` tag. A dirty tree is refused unless `ALLOW_DIRTY=1`.
- **Digests.** After a push, `build_push.sh` appends the image digest to `containers/image_digests.tsv`; commit it. `/opt/ml/IMAGE_INFO.json` in the image (commit, backend, lock hash) is copied into each run's `run_metadata.json`.
- **Lowest minor per major.** Each backend uses the oldest minor that the locked torch ships, so images run on the oldest drivers possible: CUDA 12.6 (`cu126`), CUDA 13.0 (`cu130`) and ROCm 7.2 (`rocm`; torch 2.14 ships 7.2 and 7.14). torch 2.14 is the last release with CUDA 12 wheels, so keep `cu126` on torch < 2.15. The build fails if torch's CUDA/HIP version differs from the expected one.
- **Base images.** `CUDA_BASE_IMAGE` and `ROCM_OS_IMAGE` are versioned tags; for full immutability pass them by digest (`nvidia/cuda@sha256:...`).
- **Same torch on every backend.** CUDA and ROCm images run the same torch version; kernels still differ, so compare results across backends with care.
- **ROCm drivers.** The ROCm wheel bundles the ROCm 7.2 user-space libraries; the cluster's amdgpu kernel driver must support ROCm 7.2.

---

## 4. Cluster Login-Node Setup (One-Time per Cluster)

### Step A: Pull the shared base `.sif`

```bash
# Authenticate once for private GHCR images
singularity registry login --username "<your-github-user>" docker://ghcr.io

# Pull the backend matching this cluster's GPUs (cu126, cu130, or rocm)
GHCR_OWNER=<your-github-user> bash ../ml-core/containers/pull_sif.sh cu130 ~/containers/ml-base-cu130.sif

# For reported runs, pull the immutable tag (or digest) instead of the moving one
GHCR_OWNER=<your-github-user> bash ../ml-core/containers/pull_sif.sh cu130-0.1.0-g<commit> ~/containers/ml-base-cu130-g<commit>.sif
```

### Standalone Package Usage (Git / PyPI) vs. Local Co-Development

**You do NOT need a local `../ml-core` checkout to use or reproduce a downstream project (like `ml-sno`).**

- **Standalone / Reproducible mode (recommended once `ml-core` is stable or on PyPI):**
  - **Locally:** Depend on `ml-core` via PyPI (`dependencies = ["ml-core>=0.1.0,<0.2.0"]`) or a pinned Git tag (`ml-core = { git = "https://github.com/<owner>/ml-core.git", tag = "v0.1.0" }`). Anyone cloning your project just runs `uv sync` — no `../ml-core` folder needed.
  - **On HPC:** `ml-core` is **already installed inside `ml-base-<backend>.sif`**. When creating `.venv-cluster`, you only pass `.` (plus any external research libraries you are actively editing).
- **Co-development mode (while actively modifying `ml-core` or sibling research libraries):**
  - Point `ml-sno/pyproject.toml` at `ml-core = { path = "../ml-core", editable = true }` and include `../ml-core ../neuraloperator ../torchshearlet` in `setup_project_venv.sh`.

### Step B: Create the project's layered editable venv

From your project repo root (e.g., `ml-sno/` on the login node, which has internet access):

```bash
# Co-developing sibling repos (ml-core / neuraloperator / torchshearlet):
bash ../ml-core/containers/setup_project_venv.sh \
  ~/containers/ml-base-cu130.sif \
  .venv-cluster \
  . ../ml-core ../neuraloperator ../torchshearlet
```

### Step C: Create a private cluster profile (`configs/cluster/<name>.yaml`, gitignored) + `.env`

`ml-core` ships only generic hardware runtime bases (`cluster/slurm_nvidia.yaml` for `--nv` and `cluster/slurm_rocm.yaml` for `--rocm`) where all site and resource fields (`cluster.name`, `partition`, `container`, `gpus_per_node`, `cpus_per_task`, `mem_gb`, `time`, `array_parallelism`) are **required (`???`)**.

For each real cluster (or partition), create a gitignored `configs/cluster/<cluster_name>.yaml` named after the cluster itself (not the GPU chip):

```yaml
# @package _global_
defaults:
  - /cluster/slurm_nvidia          # or /cluster/slurm_rocm for AMD ROCm GPUs/APUs
  - _self_

cluster:
  name: cluster_a

hydra:
  launcher:
    partition: <private-partition>
    account: <private-account>
    container: /scratch/user/containers/ml-base-cu130.sif
    python_bin: /scratch/user/reps/ml-sno/.venv-cluster/bin/python3
    binds:
      - /scratch/user:/scratch/user
      - /data/shared:/data/shared:ro
    gpus_per_node: 1
    tasks_per_node: 1
    cpus_per_task: 8
    mem_gb: 32
    time: "04:00:00"
    array_parallelism: 4
```

> **Tip on `binds`:** Include your `/scratch` or `/work` workspace parent directory in `binds` whenever your repos or datasets sit outside `$HOME`, so Singularity on compute nodes can resolve editable sibling repos (`../neuraloperator`, `../torchshearlet`) and `$ML_DATA_ROOT`.

And set paths in `.env` (gitignored):

```bash
ML_DATA_ROOT=/scratch/$USER/data
ML_RUNS_DIR=/scratch/$USER/runs
```

### Step D: Smoke-test GPU visibility & Submit via `submit_slurm.sh`

```bash
# 1. Quick GPU visibility check on a compute node (NVIDIA --nv or AMD --rocm)
srun --partition=<part> --gres=gpu:1 --time=00:05:00 \
  singularity exec --nv ~/containers/ml-base-cu130.sif \
  "$PWD/.venv-cluster/bin/python3" -c "import torch, ml_core; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2. Dry-run & submit Slurm sweeps from the login node (zero host Python needed!)
bash ../ml-core/containers/submit_slurm.sh ~/containers/ml-base-cu130.sif \
  experiment=santos_N128 model=fno,sno_psi2,sno_psi 'case=glob(*)' \
  cluster=cluster_a hydra.launcher.dry_run=true
```

> **AMD ROCm Notes:** Inherit `/cluster/slurm_rocm` (`--rocm`, never `--nv`), avoid CUDA-only packages like `cupy-cuda*`, and keep `MIOPEN_USER_DB_PATH=/tmp/miopen-cache` (already set in `cluster/slurm_rocm.yaml`) to prevent SQLite cache locks across array tasks.

---

## 5. Optional Interactive Analysis on a Cluster

Normally you develop locally, run batch jobs on HPC, and analyze results locally via `ml-pull` + `mlflow ui`. When you genuinely need an interactive notebook on a cluster (e.g., inspecting multi-TB datasets):

1. Build and pull the optional `dev` target (`TARGET=dev bash containers/build_push.sh cu126`).
2. Submit [containers/jupyter_slurm.sh](../containers/jupyter_slurm.sh):
   ```bash
   sbatch --partition=<part> --account=<acct> --gres=gpu:1 \
     --export=ALL,CONTAINER=$HOME/containers/ml-base-cu126-dev.sif,GPU_FLAG=--nv \
     ../ml-core/containers/jupyter_slurm.sh
   ```
3. Run the `ssh -N -L ...` tunnel printed in `logs/jupyter_<job_id>.log` and open JupyterLab locally.
