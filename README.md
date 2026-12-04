# `ml-core`

Lean, Hydra-configured PyTorch Lightning platform for reproducible ML across local workstations and heterogeneous Slurm + Singularity/Apptainer HPC clusters (NVIDIA CUDA 12/13 and AMD ROCm), with offline-safe **Spoke-and-Hub MLflow** tracking.

---

## Core Principles

1. **Strict separation of Code, Data, and Run Artifacts:**
   - **Git** tracks only source code, Hydra configs, container definitions, and curated publication outputs.
   - **Datasets** live under `$ML_DATA_ROOT` (never committed).
   - **Run outputs** live under `$ML_RUNS_DIR` (never committed).
2. **One lean platform + thin project repos (zero container sprawl):**
   - `ml-core` provides **one unified `Dockerfile`** producing **3 shared base `.sif` images** (`cu126`, `cu130`, `rocm`) reused across *all* projects.
   - Project repos layer a tiny `.venv-cluster` on top of the shared `.sif`: the project is installed editable (a `git pull` takes effect with **zero container rebuilds**) and its other dependencies, ml-core included, at the versions and git commits pinned in the project's `uv.lock`.
3. **Config-driven everything, zero presentation boilerplate:**
   - Models, datasets, normalizers, losses, optimizers, callbacks, domain cases, and **train vs. eval metrics** are declared in clean Hydra YAML bricks, validated at startup against a strict schema.
   - No hardcoded LaTeX generators or diagnostic PNG spam inside the training engine — query MLflow (`load_runs_df()`) in notebooks to build figures and `df.to_latex()` tables on demand.
4. **Offline-safe, DDP-safe Spoke-and-Hub MLflow:**
   - Compute nodes need zero internet and never touch SQLite over NFS/Lustre.
   - Only global rank 0 writes into each run/fold folder.
   - Your local workstation runs one unified **MLflow Hub** (`~/.ml-hub/mlflow.db`) across all projects and clusters (overridable per project via `MLFLOW_TRACKING_URI`).

---

## Quickstart

```bash
# 1. Install locally with uv (choose cpu, cu126, or cu130)
uv sync --extra cpu --extra dev

# 2. Run unit & integration tests
uv run pytest

# 3. Train from any project repo containing configs/config.yaml
ml-train experiment=my_smoke_test

# 4. Evaluate one run OR an entire experiment folder (swap/add any metrics at eval time!)
ml-eval "$ML_RUNS_DIR/<experiment>" --test -m configs/metrics/eval.yaml

# 5. Sync local & remote runs into your local MLflow Hub and launch the UI
ml-sync
mlflow ui --backend-store-uri "sqlite:///$HOME/.ml-hub/mlflow.db"
```

### Use it from a project repo

A project depends on `ml-core` and pins its commit in the project's `uv.lock`:

```toml
[project]
dependencies = ["ml-core"]

[tool.uv.sources]
ml-core = { git = "https://github.com/brunojuca/ml-core.git", branch = "main" }
```

On a cluster you clone only the project and run [`containers/cluster_setup.sh`](containers/cluster_setup.sh) on it: it builds a venv on the shared image from the project's `uv.lock` and installs the `ml-submit` helper. See [Environments](docs/environments.md#4-cluster-login-node-setup-one-time-per-cluster).

---

## CLI Tools

| Command      | Purpose                                                                                                       |
| :----------- | :------------------------------------------------------------------------------------------------------------ |
| `ml-train` | Hydra-driven trainer (standard `split` or K-fold CV; local, DDP, or Slurm+Singularity via `cluster=...`). |
| `ml-eval`  | Post-training checkpoint evaluation (single run or whole folder, `--test`, pluggable `--metrics-file`). |
| `ml-sync`  | Idempotent importer from on-disk run bundles into the local MLflow SQLite Hub (curves indexed by epoch).      |
| `ml-pull`  | `rsync`s lightweight run bundles (excluding `*.ckpt` by default) from HPC clusters and runs `ml-sync`.  |

---

## Documentation Guide

- **[Architecture, Hydra Guide & Workflow](docs/workflow.md)** — Spoke-and-Hub model, run bundle layout, Hydra "Lego bricks" walkthrough, and how project repos extend `ml-core`.
- **[Configuration Schema Reference](docs/config_reference.md)** — Every required (`???`) vs. optional config field, typo/validation guards, and environment variables.
- **[Environments, Shared Containers & Packaging](docs/environments.md)** — Single `Dockerfile` for CUDA 12/13 & AMD ROCm, standalone Git/PyPI usage vs. co-development editable venvs, `submit_slurm.sh`, private GHCR, and optional interactive JupyterLab on HPC.
- **[Training, DDP, Sweeps & Evaluation](docs/training_and_eval.md)** — Standard split vs. K-fold CV, YAML-driven train/eval metrics, multi-GPU DDP, Slurm array sweeps (`dry_run`, `array_parallelism`, `pack_size`), auto-resume, and cross-machine path rebasing.
- **[Reproducibility Checklist](docs/reproducibility.md)** — What each run records, what it does not, and the rules to follow before reporting a number.
- **[MLflow Hub & Analysis](docs/mlflow_hub.md)** — Why `ml-sync` exists (and direct-logging trade-offs in MLflow 3.x), single local Hub vs. per-project DB override, DDP safety, `ml-pull`, and querying with `load_runs_df()`.
