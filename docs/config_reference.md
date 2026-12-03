# Configuration Schema Reference

`ml-core` enforces a strict Hydra/OmegaConf schema ([`src/ml_core/schema.py`](../src/ml_core/schema.py)) at training startup:

- **Scientifically consequential fields are required (`???`)** — training fails fast with a clear error if omitted, preventing silent bad defaults (e.g., unintended z-score normalization on classification labels or forgotten early-stopping patience).
- **Unknown keys / typos fail fast** (e.g., `trainer.max_epchs` or `schedulr` raises `ConfigKeyError`), while legitimate project-defined Hydra config groups (such as `configs/case/*.yaml`) are automatically recognized via `hydra.runtime.choices`.
- **Operational fields** (`paths`, `cluster`, device orchestration, checkpointing) have safe defaults in [`src/ml_core/conf/base.yaml`](../src/ml_core/conf/base.yaml), with environment variable overrides documented in [`.env.example`](../.env.example).

---

## 1. Required Fields (Must Be Set Explicitly)

| Key | Type | Notes |
| :--- | :--- | :--- |
| `experiment` | `str` | Experiment name (maps directly to MLflow Experiment). |
| `run` | `str` | Base run name (a suffix is appended automatically at launch). |
| `seed` | `int` | Global random seed passed to `lightning.seed_everything(..., workers=True)`. |
| `data.csv` | `str` | Path to the manifest CSV (verified to exist on startup). |
| `data.dataset._target_` | `str` | Python import path to a `torch.utils.data.Dataset` class (+ constructor kwargs). |
| `data.loader.batch_size` | `int` | DataLoader batch size (+ optional `num_workers`, `pin_memory`, `shuffle`, etc.). |
| `model._target_` | `str` | Python import path to any `torch.nn.Module` (+ constructor kwargs). |
| `criterion._target_` | `str` | Python import path to loss function (e.g., `torch.nn.MSELoss`, `torch.nn.CrossEntropyLoss`). |
| `optimizer._target_` | `str` | Python import path to optimizer (e.g., `torch.optim.AdamW`, `lr: 1e-3`). |
| `normalization.input` | `dict \| null` | Explicit `null` for none, or `{_target_: ml_core.normalizers.Standardize}`. |
| `normalization.output` | `dict \| null` | Explicit `null` for none, or `{_target_: ml_core.normalizers.Standardize}`. |
| `trainer.max_epochs` | `int` | Maximum training epochs. |
| `trainer.patience` | `int \| null` | Early-stopping patience on `monitor`; explicitly set `null` to disable early stopping. |
| `trainer.precision` | `str` | Lightning precision string (`"32"`, `"16-mixed"`, `"bf16-mixed"`, `"64"`). |

---

## 2. Optional Fields & Safe Operational Defaults

### Experiment & Model Lifecycle

| Key | Default | Notes |
| :--- | :--- | :--- |
| `project` | `"ml-core"` | Project tag stored in MLflow (override in each project's `configs/config.yaml`). |
| `run_suffix` | `null` | Auto-resolved (`SLURM_ARRAY_JOB_ID` or UTC timestamp). Pin to share one dir across K-fold jobs or resume a run. |
| `base_model` | `null` | Checkpoint path to initialize weights (and matching normalizer buffers). |
| `monitor` | `"val_loss"` | Metric monitored by `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`. |
| `monitor_mode` | `"min"` | `"min"` or `"max"` (validated at startup and respected when extracting `best_epoch`). |
| `scheduler` | `null` | Optional LR scheduler `{_target_: ..., interval: epoch, frequency: 1}`. |
| `metrics` | `{}` | Mapping of `name -> {_target_: <any torchmetrics.Metric>}`. Empty logs only `train_loss` / `val_loss`. |
| `callbacks` | `{}` | Optional extra Lightning `Callback`s (`name -> {_target_: ...}`). |

### Data Splitting

| Key | Default | Notes |
| :--- | :--- | :--- |
| `data.k_folds` | `null` | `null` = standard split mode using `data.split_col`; integer `K` = K-fold CV using `data.fold_col`. |
| `data.split_col` | `"split"` | CSV column containing `"train"`, `"val"`/`"validation"`, `"test"` (standard mode). |
| `data.fold_col` | `"fold"` | CSV column containing fold index `0..K-1` (K-fold mode). |
| `data.group_col` | `null` | Optional group ID column; raises `ValueError` if any group leaks across splits, or if the column is not in the manifest (a typo no longer disables the check). |
| `data.sampler` | `null` | Optional custom sampler `{_target_: ...}`; falls back to `DistributedSampler` in DDP. |
| `folds` | `null` | Subset of folds to train in K-fold mode (e.g., `[0]` or `[0, 1]`). `null` trains all `K` folds. |
| `use_slurm_array_as_fold` | `false` | If `true`, maps `$SLURM_ARRAY_TASK_ID` directly to the fold index. |

### Trainer Operational Defaults

| Key | Default | Notes |
| :--- | :--- | :--- |
| `trainer.matmul_precision` | `"high"` | Enables TF32 on NVIDIA Ampere/Hopper GPUs (`"highest"`, `"high"`, `"medium"`, or `null`). |
| `trainer.accelerator` | `"auto"` | `"auto"`, `"gpu"`, `"cpu"`. |
| `trainer.devices` | `1` | Overridden automatically from `$SLURM_NTASKS_PER_NODE` when submitted via `ml_slurm`. |
| `trainer.num_nodes` | `1` | Overridden automatically from `$SLURM_JOB_NUM_NODES` when submitted via `ml_slurm`. |
| `trainer.strategy` | `"auto"` | `"auto"`, `"ddp"`, `"ddp_find_unused_parameters_true"`, etc. |
| `trainer.save_last` | `true` | Saves `last.ckpt` alongside `best.ckpt` for fault tolerance. |
| `trainer.auto_resume` | `true` | Automatically resumes from `last.ckpt` (without refitting normalizers) and preserves prior `metrics.csv` history. |
| `trainer.deterministic` | `false` | `true`, `false` or `"warn"`, passed to `L.Trainer(deterministic=...)`. `"warn"` uses deterministic algorithms where they exist and warns otherwise. |
| `provenance_packages` | `[]` | Importable packages (e.g. editable installs of sibling repos) whose version, install path and git commit/branch/dirty state go to `run_metadata.json`; dirty ones also get `git_diff_<pkg>.patch`. |
| `trainer.fast_dev_run` | `false` | Set `true` or an integer `N` for quick sanity checks. |
| `trainer.gradient_clip_val` | `null` | Optional gradient clipping norm. |
| `trainer.log_every_n_steps` | `1` | Step logging frequency. |
| `trainer.enable_progress_bar` | `true` | Set `false` for cleaner Slurm logs if desired. |
| `trainer.system_metrics_every_n_epochs` | `1` | Rank-0 GPU/CPU/RAM sampling interval into `system_metrics.csv`. |

### Paths, Cluster & Slurm Launcher

- `cluster=local` runs locally without Slurm.
- `cluster=slurm_nvidia` (`--nv`) and `cluster=slurm_rocm` (`--rocm`) are strict Slurm bases where `cluster.name`, `partition`, `container`, `gpus_per_node`, `cpus_per_task`, `mem_gb`, `time`, and `array_parallelism` are **required (`???`)** — inherit them in a gitignored `configs/cluster/<cluster_name>.yaml`.
- See [`.env.example`](../.env.example) for environment variables (`ML_DATA_ROOT`, `ML_RUNS_DIR`, `ML_HUB_DIR`, `MLFLOW_TRACKING_URI`, `ML_PYTHON_BIN`).
