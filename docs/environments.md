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
- The project itself is installed **editable (`-e`)** inside `.venv-cluster`, so a `git pull` of the project takes effect with **zero container rebuilds**. Its git dependencies (ml-core, your own libraries) come at the commits pinned in its `uv.lock`; re-run the setup after the lock changes.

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

The cluster needs only the project repo and one `.sif`. ml-core does not
have to be cloned there: it is inside the image, and the project's `uv.lock` pins the exact
ml-core commit (and any other git dependency) that the project was tested with.

### Step A: Pull the shared base `.sif`

```bash
# Authenticate once for private GHCR images
singularity registry login --username "<your-github-user>" docker://ghcr.io

# Pull the backend matching this cluster's driver (cu126, cu130, or rocm).
# Prefer the immutable tag that build_push.sh printed (or a digest from image_digests.tsv):
singularity pull ~/containers/ml-base-cu126.sif docker://ghcr.io/<owner>/ml-base:cu126-0.1.0-g<commit>
```

`containers/pull_sif.sh` does the same from an ml-core checkout. Pick the CUDA major the
driver supports: a driver that reports CUDA 12.x needs `cu126`; `cu130` needs a CUDA 13 driver.

The image carries the helper scripts in `/opt/ml/containers/` (images built from this
version on), so you can copy one out without cloning ml-core:

```bash
singularity exec ~/containers/ml-base-cu126.sif cat /opt/ml/containers/submit_slurm.sh > ~/bin/ml-submit
chmod +x ~/bin/ml-submit
```

### How a project pins ml-core and its other git dependencies

A project lists ml-core (and any of your own libraries) as git sources and commits the lock:

```toml
[tool.uv.sources]
ml-core = { git = "https://github.com/<owner>/ml-core.git", branch = "main" }
my-private-lib = { git = "ssh://git@github.com/<owner>/my-private-lib.git", branch = "main" }
```

`uv lock` records the commit of each, so anyone who clones the project and runs `uv sync`
gets the same code; `uv lock --upgrade-package ml-core` moves a pin forward. To work on
ml-core and the project together, install your local clone over the locked one:

```bash
uv sync --extra cpu --extra dev
uv pip install --no-deps -e ../ml-core
export UV_NO_SYNC=1    # otherwise the next `uv run` reinstalls the locked commit
```

### Step B: Create the project's layered venv

From the project repo root on the login node:

```bash
bash /path/to/setup_project_venv.sh ~/containers/ml-base-cu126.sif .venv-cluster .
```

It creates `.venv-cluster` on top of the image (`--system-site-packages`, so the image's GPU
PyTorch is used), installs everything in the project's `uv.lock` except torch, triton and
CUDA/ROCm wheels with `--no-deps`, then installs the project itself editable. Git
dependencies are installed at their locked commits. Private `git+ssh` dependencies need
`openssh-client` in the image (images built from this version on) and your key in `~/.ssh`;
a project can instead fetch them on the host first (with host git and your ssh key) and
install them from the local clone.

Pass more paths to install sibling clones editable instead (debugging only; such runs are
not reproducible from the lock, and `provenance_packages` records their commit and diff):

```bash
bash /path/to/setup_project_venv.sh ~/containers/ml-base-cu126.sif .venv-cluster \
  . ../ml-core ../other-lib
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
    container: /scratch/user/containers/ml-base-cu126.sif
    python_bin: /scratch/user/reps/my-project/.venv-cluster/bin/python3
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

> **Tip on `binds`:** Include your `/scratch` or `/work` workspace parent directory in `binds` whenever your repos or datasets sit outside `$HOME`, so Singularity on compute nodes can resolve the project's venv, any editable sibling clones and `$ML_DATA_ROOT`.

And set paths in `.env` (gitignored):

```bash
ML_DATA_ROOT=/scratch/$USER/data
ML_RUNS_DIR=/scratch/$USER/runs
```

### Step D: Smoke-test GPU visibility & Submit via `submit_slurm.sh`

```bash
# 1. Quick GPU visibility check on a compute node (NVIDIA --nv or AMD --rocm)
srun --partition=<part> --gres=gpu:1 --time=00:05:00 \
  singularity exec --nv ~/containers/ml-base-cu126.sif \
  "$PWD/.venv-cluster/bin/python3" -c "import torch, ml_core; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2. Dry-run & submit Slurm sweeps from the login node (zero host Python needed!)
ml-submit ~/containers/ml-base-cu126.sif \
  experiment=my_experiment 'model=glob(*)' \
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
