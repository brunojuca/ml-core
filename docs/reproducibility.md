# Reproducibility checklist

What an `ml-core` run records for you, what it cannot record, and the rules
to follow before a number goes into a paper or report.

## What every run records

| File | Content |
| --- | --- |
| `config.yaml` | The fully resolved Hydra config. |
| `run_metadata.json` | Git commit, branch and dirty flag of the working directory; for each entry of `provenance_packages`, the package version, install path, git commit/branch/dirty of an editable clone, and `source` (PEP 610 `direct_url.json`: URL and `commit_id` of a non-editable git install); SHA-256 of the manifest CSV; Python, torch, CUDA/HIP versions; container name, path, size and modification time; SHA-256 of the installed-distribution list; Slurm ids; model size; best epoch and fit time. |
| `git_diff.patch`, `git_diff_<pkg>.patch` | Uncommitted changes of the project repo and of each dirty package. |
| `environment.txt` | `name==version` of every installed distribution. |
| `metrics.csv`, checkpoints | Training history; checkpoints carry the fitted normalizers. |

## What it does not record

- **Sample files.** Only the manifest CSV is hashed. If the files it points to
  are regenerated, the hash does not change. Store a hash per file in the
  manifest (or a dataset version column) when data can be regenerated.
- **Container digest.** A `.sif` is identified by path, size and mtime, plus
  the build info baked into images from this repo (ml-core commit, backend,
  `uv.lock` hash). The registry digest is in `containers/image_digests.tsv`,
  not in the run; pull `.sif` files from immutable tags so the two match.
- **Hardware nondeterminism.** GPU kernels are not bitwise reproducible unless
  `trainer.deterministic: true`; even then results can differ across GPU
  models and library versions.

## Rules

1. **Commit before you launch.** Run from a clean commit of the project repo
   and of every editable package; list those packages in
   `provenance_packages` so their commits are recorded. A dirty run is for
   debugging only.
2. **Pin the environment.** Images install from `uv.lock` and get an
   immutable `<backend>-<version>-g<commit>` tag; project venvs install from
   the project's `uv.lock`. Never rebuild a tag in place. `environment.txt`
   lets you check two runs used the same packages.
3. **Fix the protocol before looking at the test split.** Choose metrics,
   splits, normalization, early stopping and the checkpoint rule on
   train/val, then evaluate on test once per final configuration.
4. **More than one seed.** Report mean and spread over at least 3 seeds (5 is
   better) before claiming one model beats another. A single-seed difference
   is not evidence.
5. **Compare with a trivial baseline.** Report a baseline that needs no
   training (e.g. predicting the mean, or the identity map for
   time-stepping), so readers can tell how much the model learned.
6. **Record deviations.** When reproducing published work, keep a list of
   every setting the paper does not state and the value you chose, and every
   place you depart from it.
7. **Leakage checks on.** Set `data.group_col` whenever samples share a source
   (same specimen, trajectory or simulation); a misspelled column now raises.
8. **Determinism where it is cheap.** Use `trainer.deterministic: warn` for
   reported runs; it costs little and flags non-deterministic ops.
