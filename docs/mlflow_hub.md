# MLflow Hub & Experiment Analysis

## 1. One Local MLflow Hub Across All Projects (With Per-Project Override)

By default, `ml-core` uses **one local MLflow SQLite Hub** on your workstation:

```text
~/.ml-hub/
├── clusters.yaml          # Private SSH remotes for ml-pull (never committed)
├── mlflow.db              # Single SQLite backend across all projects & clusters
├── mlartifacts/           # Compact configs, metadata, and eval_metrics.json
└── synced/
    ├── cluster_a/         # rsync'd lightweight run bundles from Cluster A
    ├── cluster_b/         # rsync'd lightweight run bundles from Cluster B
    └── cluster_c/         # rsync'd lightweight run bundles from Cluster C
```

MLflow cleanly isolates projects by **Experiment name** and tags (`project`, `cluster`, `hardware.gpu`, `mlflow.source.git.commit`, `dataset.csv_sha256`), so one `mlflow ui` lets you compare everything without juggling servers.

If a sensitive project ever needs an isolated store, set `MLFLOW_TRACKING_URI=sqlite:////path/to/project/mlflow.db` in that project's `.env`.

---

## 2. Why `ml-sync` Exists (and Direct-Logging Trade-Offs)

A common question is: *can training log directly to MLflow without `ml-sync`?* Under multi-cluster, offline compute-node constraints:

1. **MLflow 3.x deprecated & disabled `FileStore` (`file://./mlruns`) by default** — MLflow now requires a database backend (SQLite/PostgreSQL) or HTTP tracking server.
2. **Shared SQLite on Lustre/GPFS breaks under parallel Slurm jobs** (`database is locked` / corruption when multiple folds or sweep tasks write concurrently).
3. **3 disconnected clusters cannot write to your laptop's DB**, so any architecture that consolidates all 3 clusters into one local MLflow UI *must* have a pull/import step on your workstation.

Therefore, `ml-train` and `ml-eval` write simple, crash-safe files (`config.yaml`, `run_metadata.json`, `metrics.csv`, `system_metrics.csv`, `eval_metrics.json`), and `ml-sync` ingests them into `~/.ml-hub/mlflow.db` incrementally and idempotently:

- **Epoch-aligned curves:** `metrics.csv` rows are indexed in MLflow by `epoch` (`0, 1, ...`), so runs with different batch sizes compare directly on the X-axis.
- **Resume-aware:** if a previously synced run is resumed for additional epochs or re-evaluated with new metrics, `ml-sync` appends the new epochs and updates `training.epochs_run`, `training.best_epoch`, `best.*`, and `eval.*` cleanly.
- **When you run `ml-pull`:** `ml-sync` runs automatically right after `rsync` — nothing extra to call.
- **When you train locally:** run `ml-sync` afterward (or `ml-sync --watch 30` for live curves).

### Multi-GPU / Multi-Node DDP Safety

1. **In-memory all-reduce:** `LitModule` logs losses with `sync_dist=True` and updates `torchmetrics` across all GPUs/nodes before writing epoch rows.
2. **Rank-0-only file writers:** Only global rank 0 writes `config.yaml`, `metrics.csv`, `system_metrics.csv`, `run_metadata.json`, and checkpoints.
3. **Zero lock contention across parallel folds:** Slurm array tasks write to isolated `fold_<k>/` directories; SQLite is never touched on Lustre/GPFS.
4. **Single-writer Hub ingestion:** `ml-sync` runs on your workstation as the sole SQLite writer. Single-split runs map to one flat MLflow run; K-fold runs map to a parent run (with `eval.<split>.<metric>.mean` / `.std`) + nested child runs per fold.

---

## 3. Pulling Cluster Results & Launching the UI

Create `~/.ml-hub/clusters.yaml` once on your local machine (outside Git):

```yaml
clusters:
  cluster_a:
    host: user@cluster-a.example.org
    runs_dir: /scratch/user/ml-runs
  cluster_b:
    host: user@cluster-b.example.org
    runs_dir: /scratch/user/ml-runs
  cluster_c:
    host: user@cluster-c.example.org
    runs_dir: /work/user/ml-runs
```

Pull lightweight bundles (skipping `*.ckpt` by default) and sync:

```bash
ml-pull cluster_a cluster_b        # rsync + ml-sync
ml-pull cluster_a --include-ckpts  # include checkpoints when needed locally
ml-sync "$ML_RUNS_DIR"             # sync local workstation runs
```

Re-running `ml-pull` is safe and cheap: rsync copies only what changed and `ml-sync` updates the existing MLflow runs. After `ml-submit --eval` on the cluster (see [training_and_eval.md §5](training_and_eval.md#5-post-training-evaluation-ml-eval)), the next `ml-pull` adds `eval/<split>/<metric>` and the `eval.*` tags to each run. Baseline runs (`kind: baseline`) appear as ordinary runs in the same experiment, so they can be compared with the models directly.

Open MLflow UI locally (zero HPC GPUs wasted):

```bash
mlflow ui --backend-store-uri "sqlite:///$HOME/.ml-hub/mlflow.db" --port 5000
```

---

## 4. Querying Runs, Plotting & Generating LaTeX Tables on Demand

Instead of hardcoding LaTeX/plotting logic inside the training engine, query the Hub directly from notebooks or paper scripts:

```python
from ml_core.tracking import load_runs_df

df = load_runs_df(
    "my_study",
    filter_string="tags.cluster = 'cluster_a'",
)

table = df[
    [
        "tags.mlflow.runName",
        "tags.model",
        "tags.case",
        "metrics.eval/test/rel_l2",
        "metrics.eval/test/ssim",
        "metrics.model/parameters",
    ]
].sort_values(["tags.case", "metrics.eval/test/rel_l2"])

# Export publication-ready LaTeX on demand (English, Portuguese, custom columns — anything!)
print(table.to_latex(index=False, float_format="%.4f", booktabs=True))
```
