# Architecture, Hydra Guide & End-to-End Workflow

## 1. The Spoke-and-Hub Model

Across multiple disconnected HPC clusters whose compute nodes lack internet access (and whose datasets may be private), `ml-core` uses the **Spoke-and-Hub** model:

- **Spokes (each HPC cluster + your local machine):**
  - Training writes lightweight, crash-safe **run bundles** under `$ML_RUNS_DIR/<experiment>/<run_id>/`.
  - Zero network access needed on compute nodes; zero concurrent SQLite writes on Lustre/GPFS.
- **Hub (your local workstation):**
  - `ml-pull` transfers metadata, CSVs, and eval metrics via `rsync` (skipping heavy `*.ckpt` files by default).
  - `ml-sync` is the single writer to your local MLflow SQLite Hub (`~/.ml-hub/mlflow.db`), indexing training curves cleanly by `epoch`.
  - You inspect curves interactively in `mlflow ui` and query across all clusters with `load_runs_df()`.

---

## 2. Minimal On-Disk Run Bundle Layout

Single-split run (`data.k_folds: null`):

```text
<ML_RUNS_DIR>/<experiment>/<run_id>/
├── config.yaml              # Resolved Hydra config (saved atomically by rank 0)
├── run_metadata.json        # Git SHA/branch/dirty, packages, dataset SHA-256, hardware, model size, best_epoch, fit time
├── git_diff.patch           # Uncommitted diff if repo was dirty at launch
├── git_diff_<pkg>.patch     # Same, for each dirty package in provenance_packages
├── environment.txt          # name==version of every installed distribution
├── best.ckpt, last.ckpt     # Checkpoints (include encapsulated normalizer buffers)
├── metrics.csv              # Lightning CSVLogger output (preserved across auto-resumes)
├── system_metrics.csv       # Rank-0 GPU/VRAM/CPU/RAM samples
├── eval_metrics.json        # Post-hoc split metrics written by ml-eval
└── per_sample_<split>.csv   # Per-sample losses & metrics (plus per_group_<split>.csv if grouped)
```

For K-fold CV (`data.k_folds: K`), each fold's files (`run_metadata.json`, checkpoints, CSVs, `eval_metrics.json`) live under `fold_0/`, `fold_1/`, ..., while `config.yaml` stays at the run root.

---

## 3. Hydra YAML Organization ("Lego Bricks" Mental Model)

Hydra organizes configuration into independent folders (**config groups**):

```text
configs/
├── config.yaml         # Base plate: inherits ml-core `base`, picks default brick from each group
├── case/               # Optional domain brick (e.g., PDE benchmark case & boundary padding)
├── data/               # Brick: WHICH dataset & split scheme?
├── model/              # Brick: WHICH architecture & hyperparams?
├── metrics/            # Brick: WHICH torchmetrics to compute?
├── cluster/            # Brick: WHERE to run? (gitignored configs/cluster/*.yaml inheriting slurm_nvidia / slurm_rocm)
└── experiment/         # Preset recipe: overrides bricks & hyperparams for one study
```

**Simple rules to keep configs readable:**
- **`data/*.yaml`, `model/*.yaml`, `metrics/*.yaml`, and domain groups like `case/*.yaml`** are plain dicts scoped to their own folder name — **never put `# @package _global_` in them**.
- Only **`experiment/*.yaml`** and **`cluster/*.yaml`** use `# @package _global_`, because a study preset or cluster profile intentionally overrides multiple top-level sections at once.
- From the CLI, swap any brick by folder name (`model=sno_psi2`, `case=multi_angle_shocks`, `cluster=cluster_a`) or tweak any nested field (`optimizer.lr=5e-4`). Add `-m` to sweep (`-m model=fno,sno_psi2 'case=glob(*)'`).

---

## 4. Extending `ml-core` in a Project Repository

1. Depend on `ml-core` in `pyproject.toml` (editable sibling path during co-development, or pinned Git tag / PyPI version for standalone reproduction).
2. Add only domain code under `src/<project>/` (data generators, PyTorch `Dataset`s, custom models/metrics if not already in PyTorch/`torchmetrics`).
3. Create `configs/config.yaml` inheriting `base` with `hydra.searchpath: [pkg://ml_core.conf]` so `ml-core`'s `base`, `paths/`, and `cluster/` (`local`, `slurm_nvidia`, `slurm_rocm`) are available automatically.
4. Run `ml-train` locally (or `submit_slurm.sh` on a cluster login node) directly from your project root — it auto-detects `$PWD/configs/config.yaml`.
5. Keep private accounts, partitions, hostnames, and data paths in `.env` (gitignored), `configs/cluster/*.yaml` (gitignored), and `~/.ml-hub/clusters.yaml`.
