# Training, Distributed DDP, Sweeps & Evaluation

## 1. Standard Splits vs. K-Fold Cross-Validation

`SplitDataModule` supports both modes natively from a manifest CSV:

- **Standard split (`data.k_folds: null`, `data.split_col: split`):**
  Reads `"train"`, `"val"`, `"test"` directly from `split_col`. Outputs land cleanly at `<run_dir>/` (no `fold_0/` nesting).
- **K-fold CV (`data.k_folds: 5`, `data.fold_col: fold`):**
  For fold `k`: `fold == k` is test, `(k + 1) % K` is validation, remaining folds are train. Outputs land under `<run_dir>/fold_<k>/`.
- Set `data.group_col` (e.g. `rock_id` or `plug_id`) to automatically assert zero group overlap across splits.

---

## 2. Config-Driven Metrics (Separate for Training vs. Evaluation)

Declare metrics directly in YAML under `configs/metrics/` — zero Python wrapper boilerplate needed:

```yaml
# configs/metrics/pde_train.yaml (fast metrics logged every epoch)
mse:
  _target_: torchmetrics.MeanSquaredError
rel_l2:
  _target_: ml_core.metrics.RelativeL2Error
```

```yaml
# configs/metrics/pde_eval.yaml (adds heavier metrics computed post-hoc)
defaults:
  - pde_train
ssim:
  _target_: ml_core.metrics.SampleSSIM
grad_rel_l2:
  _target_: ml_core.metrics.RelativeL2Error
  gradient: true
```

### Metric units (`metrics_space`)

The loss is always computed on normalized targets (see `normalization`). Metrics are computed in
**physical** units by default: predictions are denormalized first. Set `metrics_space: normalized`
to score in the loss space instead, e.g. to match a paper that reports errors on z-scored data.
It applies to per-epoch metrics and to `ml-eval` (read from the run's saved config).

```yaml
normalization:
  input: {_target_: ml_core.normalizers.Standardize}
  output: {_target_: ml_core.normalizers.Standardize}
metrics_space: normalized   # default: physical
```

---

## 3. Training Locally & Auto-Resume

```bash
# Quick local run
ml-train experiment=my_smoke

# Override any Hydra config brick or value
ml-train experiment=my_study model=model_b case=case_1

# Local multirun sweep across models and cases
ml-train -m experiment=my_study model=model_a,model_b case=case_1,case_2

# 1-batch sanity check
ml-train experiment=my_study trainer.fast_dev_run=true
```

- `ModelCheckpoint` saves both `best.ckpt` and `last.ckpt` by default (`trainer.save_last=true`).
- Re-running with the same `run_suffix=<id>` automatically resumes from `last.ckpt` (`trainer.auto_resume=true`), skips refitting normalizers (already stored in `last.ckpt`), and preserves pre-resume `metrics.csv` rows.

---

## 4. Submitting Sweeps & DDP to Slurm + Singularity

`hydra/launcher=ml_slurm` generates a Slurm array script wrapping `srun singularity exec [--nv|--rocm] ... python3 -m ml_core.train ...` without pickling Python callables across host/container boundaries.

Because cluster login nodes typically do not have your Python stack installed on the host OS (it lives inside `<base>.sif` + `.venv-cluster`, while `sbatch` lives on the host), use [`containers/submit_slurm.sh`](../containers/submit_slurm.sh) (installed as `ml-submit`, see [environments.md](environments.md#step-a-pull-the-shared-base-sif)): it runs Hydra validation + script generation inside `<base>.sif` and invokes host `sbatch` automatically.

### Pre-Flight Safety Guards (Fail Fast Before `sbatch`)

Before submitting, the launcher validates:
- All required resource/site fields are explicitly set (`cluster.name`, `partition`, `container`, `gpus_per_node`, `cpus_per_task`, `mem_gb`, `time`, `array_parallelism`).
- **DDP alignment:** when `gpus_per_node > 0`, `tasks_per_node` must match `gpus_per_node` (prevents requesting 4 GPUs with 1 task and leaving 3 GPUs idle).
- **Container & bind existence (on live submission):** verifies the `.sif` image and every host bind source path exist on the login node before queueing.
- **Collision-free sweeps:** multi-job sweeps auto-assign unique per-job suffixes (`slurm<job_id>_j<idx>`) unless you explicitly pin `run_suffix=` (e.g., for K-fold CV).
- **Time-limit requeue:** with `requeue_signal` set (default `B:USR1@120`), the script adds `#SBATCH --requeue` and traps the signal in the batch shell. About 2 minutes before the time limit it runs `scontrol requeue <array_job>_<task>`; the next attempt keeps the same `SLURM_ARRAY_JOB_ID`, so it reuses the run directory and resumes from `last.ckpt` (at most one epoch is lost). Set `requeue_signal: null` to disable.
- **Packs keep going:** inside a pack, a failing run no longer stops the remaining runs; the array task exits with status 1 at the end if any run failed, so `sacct` shows the failure.

### Always Dry-Run First

Assuming you created a gitignored profile `configs/cluster/cluster_a.yaml` (inheriting `/cluster/slurm_nvidia` or `/cluster/slurm_rocm`):

```bash
ml-submit ~/containers/ml-base-cu126.sif \
  experiment=my_study \
  model=model_a,model_b,model_c \
  'case=glob(*)' \
  cluster=cluster_a \
  hydra.launcher.pack_size=3 \
  hydra.launcher.array_parallelism=4 \
  hydra.launcher.dry_run=true
```

Remove `hydra.launcher.dry_run=true` once the generated `submit.sbatch` and `commands.sh` look right.

### Packing: several runs per array task

Each sweep job is one line of `commands.sh`; each array task runs `pack_size` of them, and
`array_parallelism` caps how many array tasks run at once.

- **Sequential (default).** The runs of a pack run one after another on the same GPU. This only
  reduces the number of jobs in the queue.
- **Parallel** (`hydra.launcher.pack_parallel=true`). The runs of a pack start together, slot `k`
  pinned to GPU `k % pack_gpus` (`CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`), as `srun
  --overlap` steps. `pack_gpus` defaults to the GPUs found on the node (`nvidia-smi -L`, else
  `/dev/dri/renderD*`). Each slot writes its own log, `<logs_dir>/<job>_<array id>_<task>_slot<k>.log`.
  Requires `tasks_per_node=1` (no DDP). Use it when one run is far from filling a GPU, or when
  the partition hands out whole multi-GPU nodes:

```bash
# Partition allocates whole 4-GPU nodes and has no GPU GRES: 4 runs per node, one per GPU
ml-submit ~/containers/ml-base-cu126.sif experiment=my_study 'model=glob(*)' cluster=cluster_a \
  hydra.launcher.gpus_per_node=0 hydra.launcher.pack_size=4 hydra.launcher.pack_parallel=true
```

With `gpus_per_node > 0`, request as many GPUs as `pack_size` (and set `pack_gpus` if needed);
`pack_size` larger than the GPU count puts several runs on one GPU, which multiplies its memory
use. Size `cpus_per_task` and `mem_gb` for the whole pack.

### Multi-GPU / Multi-Node DDP

```bash
ml-submit ~/containers/ml-base-cu126.sif \
  experiment=my_3d_study folds="[0],[1],[2],[3],[4]" \
  run_suffix=ddp01 cluster=cluster_a \
  hydra.launcher.gpus_per_node=4 hydra.launcher.tasks_per_node=4 \
  hydra.launcher.nodes=1 hydra.launcher.array_parallelism=2
```

The launcher automatically forwards `trainer.devices=$SLURM_NTASKS_PER_NODE` and `trainer.num_nodes=$SLURM_JOB_NUM_NODES` to Lightning.

---

## 5. Post-Training Evaluation (`ml-eval`)

Keep `--test` for final reporting once model selection on `train`/`val` is done. `ml-eval` accepts either a single run directory OR a parent experiment folder (discovering every run under it automatically):

```bash
# Evaluate train + val using the metrics saved in config.yaml
ml-eval "$ML_RUNS_DIR/<experiment>/<run_id>"

# Batch-evaluate every run in an experiment with a richer post-hoc metrics YAML
ml-eval "$ML_RUNS_DIR/<experiment>" --test -m configs/metrics/pde_eval.yaml

# Or add a single ad-hoc metric on the fly
ml-eval "$ML_RUNS_DIR/<experiment>/<run_id>" --test \
  -s metrics.r2._target_=ml_core.metrics.PooledR2Score
```

- **Outputs (in the run folder):** `eval_metrics.json` (split metrics), `per_sample_<split>.csv` (plus `per_group_<split>.csv` when the dataset defines `group(idx)`), and `eval_info.json`: the splits, the resolved metric set, the checkpoints used, the package commits, the venv's `SETUP_MODE` and the Slurm job. `ml-sync` logs the metrics as `eval/<split>/<metric>` and tags the run with `eval.signature`, `eval.created_at`, `eval.setup_mode`, `eval.metrics_file`.
- **`--skip-done`:** skip runs whose `eval_info.json` matches the request (same splits, metric set and checkpoints). A retrained or resumed run, or a new metrics YAML, is evaluated again. A code fix is not detected: after one, evaluate without `--skip-done` (or with `--force` on the cluster).
- **Skipped always:** baseline runs (`kind: baseline` in `config.yaml`, written by a training-free baseline with its own `eval_metrics.json`) and runs without `best.ckpt` (listed as a warning).
- **Cross-machine path rebasing:** if you pull checkpoints from a remote cluster (`ml-pull cluster_a --include-ckpts`) and evaluate them locally where the dataset lives at your local `$ML_DATA_ROOT`, `ml-eval` automatically rebases the baked remote `paths.data_dir` prefix onto your local `$ML_DATA_ROOT` without modifying `config.yaml`.

### On a cluster: `ml-submit --eval`

Evaluate where the checkpoints and data are, with the same cluster profile as training. From the project root on the login node:

```bash
# Dry-run: writes submit.sbatch + commands.sh (one line per run) under $ML_RUNS_DIR/.slurm/
ml-submit <sif> --eval cluster=<name> --dry-run \
  -- runs/<experiment> --test -m configs/metrics/<eval>.yaml

# Submit
ml-submit <sif> --eval cluster=<name> \
  -- runs/<experiment> --test -m configs/metrics/<eval>.yaml
```

- Before `--`: the cluster profile, any `hydra.launcher.*` override (`pack_size`, `time`, ...), `--dry-run`, `--force`. After `--`: the `ml-eval` arguments, unchanged; several targets are fine.
- Each run to evaluate is one line of the array, packed like training (`pack_size`, `pack_parallel`). The job is named `ml-eval` and is not requeued. Logs go to `$ML_RUNS_DIR/.slurm/logs/`.
- Runs already evaluated the same way are left out, so re-running the same command after more runs finish evaluates only the new ones. `--force` re-evaluates everything.
- Evaluate final runs from the environment they were trained in (`.venv-cluster/SETUP_MODE` = `locked`); `eval_info.json` records it.

Then, on your workstation, `ml-pull <cluster>` brings `eval_metrics.json` and `eval_info.json` into MLflow (see [mlflow_hub.md](mlflow_hub.md)).

