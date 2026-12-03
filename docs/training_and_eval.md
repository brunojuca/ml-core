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

---

## 3. Training Locally & Auto-Resume

```bash
# Quick local run
ml-train experiment=santos_smoke

# Override any Hydra config brick or value
ml-train experiment=santos_50ep model=sno_psi2 case=multi_angle_shocks

# Local multirun sweep across models and cases
ml-train -m experiment=santos_50ep model=fno,sno_psi2,sno_psi case=anisotropic_ridge_advect,multi_angle_shocks

# 1-batch sanity check
ml-train experiment=santos_N128 trainer.fast_dev_run=true
```

- `ModelCheckpoint` saves both `best.ckpt` and `last.ckpt` by default (`trainer.save_last=true`).
- Re-running with the same `run_suffix=<id>` automatically resumes from `last.ckpt` (`trainer.auto_resume=true`), skips refitting normalizers (already stored in `last.ckpt`), and preserves pre-resume `metrics.csv` rows.

---

## 4. Submitting Sweeps & DDP to Slurm + Singularity

`hydra/launcher=ml_slurm` generates a Slurm array script wrapping `srun singularity exec [--nv|--rocm] ... python3 -m ml_core.train ...` without pickling Python callables across host/container boundaries.

Because cluster login nodes typically do not have your Python stack installed on the host OS (it lives inside `<base>.sif` + `.venv-cluster`, while `sbatch` lives on the host), use [`containers/submit_slurm.sh`](../containers/submit_slurm.sh): it runs Hydra validation + script generation inside `<base>.sif` and invokes host `sbatch` automatically.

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
bash ../ml-core/containers/submit_slurm.sh ~/containers/ml-base-cu130.sif \
  experiment=santos_N128 \
  model=fno,sno_psi2,sno_psi \
  'case=glob(*)' \
  cluster=cluster_a \
  hydra.launcher.pack_size=3 \
  hydra.launcher.array_parallelism=4 \
  hydra.launcher.dry_run=true
```

Remove `hydra.launcher.dry_run=true` once the generated `submit.sbatch` and `commands.sh` look right.

### Multi-GPU / Multi-Node DDP

```bash
bash ../ml-core/containers/submit_slurm.sh ~/containers/ml-base-cu130.sif \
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

- **Outputs:** flat `eval_metrics.json` and `per_sample_<split>.csv` (plus `per_group_<split>.csv` when the dataset defines `group(idx)`).
- **Cross-machine path rebasing:** if you pull checkpoints from a remote cluster (`ml-pull cluster_a --include-ckpts`) and evaluate them locally where the dataset lives at your local `$ML_DATA_ROOT`, `ml-eval` automatically rebases the baked remote `paths.data_dir` prefix onto your local `$ML_DATA_ROOT` without modifying `config.yaml`.
