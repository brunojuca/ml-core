#!/usr/bin/env bash
# Set up a project that uses ml-core on a Slurm + Singularity/Apptainer cluster.
#
# Only the project repo needs to be cloned. Everything else comes from its uv.lock:
#   - git dependencies (ml-core, your own libraries) are fetched on the login node at their
#     locked commits into <project>/.deps/ (host git, so your ssh key works for private repos)
#     and installed from there, so each run records the commit (direct_url.json);
#   - registry packages are installed at their locked versions with --no-deps;
#   - torch, triton and the CUDA/ROCm wheels are NOT installed: the venv sits on top of the
#     shared ml-base image (--system-site-packages) and uses its GPU build of PyTorch.
# The project itself is installed editable, so `git pull` needs no re-run unless uv.lock changed.
#
# Usage:
#   cluster_setup.sh <base.sif> [options]
#
# Options:
#   --project DIR    Project root (default: current directory).
#   --dev [DIR ...]  Install local clones editable instead of the locked commits (debugging;
#                    not reproducible from the lock). Without DIRs: ../ml-core plus the
#                    project's `dev-repos` (see below), each one only if it exists.
#   --venv DIR       Venv path, relative to the project (default: .venv-cluster).
#   --extra NAME     Lock extra to export (default: the project's `extra`, else none).
#   --cluster NAME   Write configs/cluster/NAME.yaml from configs/cluster/example.yaml.template
#                    with this image as `container` (kept if it already exists).
#   --bin-dir DIR    Where to install the `ml-submit` helper (default: ~/bin).
#   --no-submit      Do not install `ml-submit`.
#   -h, --help       Show this help.
#
# Project settings (optional), in the project's pyproject.toml:
#   [tool.ml-core.cluster-setup]
#   dev-repos = ["../my-lib", "../my-other-lib"]   # used by --dev, next to ../ml-core
#   extra = "cu126"                                # lock extra to export
#
# A project usually calls this through a short wrapper that fetches ml-core at the commit
# pinned in its uv.lock and runs this file from there (see docs/environments.md).

set -euo pipefail

usage() { sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

SIF=""
PROJECT="$PWD"
MODE="locked"
DEV_DIRS=()
VENV=".venv-cluster"
EXTRA=""
CLUSTER=""
BIN_DIR="$HOME/bin"
INSTALL_SUBMIT=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --dev)
      MODE="dev"; shift
      while [[ $# -gt 0 && "$1" != -* ]]; do DEV_DIRS+=("$1"); shift; done
      ;;
    --venv) VENV="$2"; shift 2 ;;
    --extra) EXTRA="$2"; shift 2 ;;
    --cluster) CLUSTER="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --no-submit) INSTALL_SUBMIT=0; shift ;;
    -*) echo "Unknown option: $1 (see --help)" >&2; exit 2 ;;
    *)
      if [[ -z "$SIF" ]]; then SIF="$1"; shift
      else echo "Unexpected argument: $1 (see --help)" >&2; exit 2; fi
      ;;
  esac
done

[[ -n "$SIF" ]] || { usage >&2; exit 2; }
[[ -f "$SIF" ]] || { echo "Error: image not found: $SIF" >&2; exit 1; }
SIF="$(cd "$(dirname "$SIF")" && pwd)/$(basename "$SIF")"
PROJECT="$(cd "$PROJECT" && pwd)"
PARENT="$(dirname "$PROJECT")"
[[ -f "$PROJECT/pyproject.toml" ]] || { echo "Error: no pyproject.toml in $PROJECT" >&2; exit 1; }
[[ -f "$PROJECT/uv.lock" ]] || { echo "Error: no uv.lock in $PROJECT (run \`uv lock\` and commit it)" >&2; exit 1; }
RUNTIME="${SINGULARITY_BIN:-$(command -v apptainer || command -v singularity || true)}"
[[ -n "$RUNTIME" ]] || { echo "Error: neither apptainer nor singularity is on PATH" >&2; exit 1; }
command -v git >/dev/null || { echo "Error: git is not on PATH" >&2; exit 1; }

cd "$PROJECT"
[[ "$VENV" = /* ]] || VENV="$PROJECT/$VENV"
BINDS=(-B "$PROJECT")
in_sif() { "$RUNTIME" exec "${BINDS[@]}" "$SIF" "$@"; }
step() { printf '\n==> %s\n' "$*"; }

# [tool.ml-core.cluster-setup] from pyproject.toml, read with the image's Python (3.11+).
project_setting() {
  in_sif /opt/ml/bin/python3 - "$PROJECT/pyproject.toml" "$1" <<'PY'
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], "rb")).get("tool", {}).get("ml-core", {}).get("cluster-setup", {})
val = cfg.get(sys.argv[2])
if isinstance(val, list):
    print("\n".join(map(str, val)))
elif val is not None:
    print(val)
PY
}

step "Project: $PROJECT"
step "Image: $SIF"
in_sif cat /opt/ml/IMAGE_INFO.json 2>/dev/null || echo "(no /opt/ml/IMAGE_INFO.json: image built before it existed)"

# The project must be visible at the same path inside the container (bound with -B). If a
# component of the path is a symlink (e.g. a workspace dir pointing to scratch storage), or the
# site config ignores user binds, it is not, and every later step would fail obscurely.
if ! in_sif test -r "$PROJECT/pyproject.toml" 2>/dev/null; then
  real="$(cd "$PROJECT" && pwd -P)"
  echo "Error: $PROJECT/pyproject.toml is not visible inside the container." >&2
  if [[ "$real" != "$PROJECT" ]]; then
    echo "  The path goes through a symlink (real path: $real)." >&2
    echo "  Run from the real path instead:  cd \"$real\" && scripts/cluster_setup.sh ..." >&2
  else
    echo "  Check that $RUNTIME allows user binds here:" >&2
    echo "    $RUNTIME exec -B \"$PROJECT\" \"$SIF\" ls \"$PROJECT\"" >&2
  fi
  exit 1
fi

[[ -n "$EXTRA" ]] || EXTRA="$(project_setting extra)"
EXTRA_ARGS=()
[[ -z "$EXTRA" ]] || EXTRA_ARGS=(--extra "$EXTRA")

if [[ "$MODE" == "dev" ]]; then
  BINDS+=(-B "$PARENT")
  if [[ ${#DEV_DIRS[@]} -eq 0 ]]; then
    [[ -d "$PARENT/ml-core" ]] && DEV_DIRS+=("$PARENT/ml-core")
    while IFS= read -r d; do
      [[ -n "$d" ]] || continue
      [[ "$d" = /* ]] || d="$PROJECT/$d"
      if [[ -d "$d" ]]; then DEV_DIRS+=("$d"); else echo "    (skipping missing dev repo $d)"; fi
    done <<< "$(project_setting dev-repos)"
  fi
fi

# ---------------------------------------------------------------------------------------------
# 1. Pinned requirements from uv.lock, without torch / triton / CUDA wheels.
# ---------------------------------------------------------------------------------------------
step "Exporting pinned requirements from uv.lock${EXTRA:+ (extra: $EXTRA)}"
TMP="$(mktemp -d "$PROJECT/.cluster_setup.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
in_sif /opt/uv/uv export --project "$PROJECT" --frozen --no-dev --no-emit-project \
    --no-hashes --no-header --no-annotate "${EXTRA_ARGS[@]}" \
  | grep -vE '^\s*(#|$|-e )' \
  | grep -viE '^(torch|triton|pytorch-triton[a-z-]*|cuda-[a-z0-9-]+)==' \
  | grep -viE '^nvidia-(cublas|cuda|cudnn|cufft|cufile|curand|cusolver|cusparse|cusparselt|nccl|nvjitlink|nvshmem|nvtx)[a-z0-9-]*==' \
  > "$TMP/all.txt" || true
[[ -s "$TMP/all.txt" ]] || { echo "Error: export from uv.lock produced nothing" >&2; exit 1; }

# Git-pinned lines look like:  name @ git+ssh://git@github.com/o/r.git@<sha> ; marker
GIT_RE='^[A-Za-z0-9_.-]+ @ git\+'
grep -vE "$GIT_RE" "$TMP/all.txt" > "$TMP/reqs.txt" || true

# In dev mode, a git dependency whose clone is in DEV_DIRS is replaced by the editable clone.
EDITABLE=()
declare -A DEV_BY_NAME=()
if [[ "$MODE" == "dev" ]]; then
  step "Dev mode: editable local clones (runs are NOT reproducible from uv.lock)"
  for d in "${DEV_DIRS[@]}"; do
    [[ "$d" = /* ]] || d="$PROJECT/$d"
    [[ -f "$d/pyproject.toml" ]] || { echo "Error: not a Python project: $d" >&2; exit 1; }
    d="$(cd "$d" && pwd)"
    case "$d" in "$PARENT"/*|"$PROJECT"/*) ;; *) BINDS+=(-B "$d") ;; esac
    name="$(in_sif /opt/ml/bin/python3 -c 'import sys,tomllib;print(tomllib.load(open(sys.argv[1],"rb"))["project"]["name"])' "$d/pyproject.toml")"
    DEV_BY_NAME["$(echo "$name" | tr 'A-Z_.' 'a-z--')"]="$d"
    printf '    %-16s %-40s %s\n' "$name" "$d" "$(git -C "$d" rev-parse --short=12 HEAD 2>/dev/null || echo '?')"
    EDITABLE+=(-e "$d")
  done
fi

# ---------------------------------------------------------------------------------------------
# 2. Git dependencies: fetch at the locked commit on the host, install from the local clone.
# ---------------------------------------------------------------------------------------------
GIT_LINES="$(grep -E "$GIT_RE" "$TMP/all.txt" || true)"
if [[ -n "$GIT_LINES" ]]; then
  step "Git dependencies at their locked commits (.deps/)"
  mkdir -p "$PROJECT/.deps"
fi
while IFS= read -r line; do
  [[ -n "$line" ]] || continue
  name="${line%% @ *}"
  key="$(echo "$name" | tr 'A-Z_.' 'a-z--')"
  if [[ -n "${DEV_BY_NAME[$key]:-}" ]]; then
    printf '    %-16s editable clone instead\n' "$name"
    continue
  fi
  spec="${line#* @ git+}"; spec="${spec%% ;*}"; spec="${spec%% }"
  url="${spec%@*}"; sha="${spec##*@}"
  marker=""; [[ "$line" == *";"* ]] && marker=" ;${line#*;}"
  dir="$PROJECT/.deps/$name"
  if [[ ! -d "$dir/.git" ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
  else
    git -C "$dir" remote set-url origin "$url"
  fi
  if ! git -C "$dir" cat-file -e "$sha^{commit}" 2>/dev/null; then
    git -C "$dir" fetch -q --depth 1 origin "$sha" 2>/dev/null || git -C "$dir" fetch -q origin
  fi
  git -C "$dir" -c advice.detachedHead=false checkout -q --force --detach "$sha"
  git -C "$dir" clean -qfdx
  printf '    %-16s %s  (%s)\n' "$name" "${sha:0:12}" "$url"
  echo "$name @ git+file://$dir@$sha$marker" >> "$TMP/reqs.txt"
done <<< "$GIT_LINES"

# ---------------------------------------------------------------------------------------------
# 3. Fresh layered venv on top of the image's Python (inherits its PyTorch build).
# ---------------------------------------------------------------------------------------------
step "Creating $VENV"
in_sif /opt/uv/uv venv -q --clear --system-site-packages --python /opt/ml/bin/python3 "$VENV"
cp "$TMP/reqs.txt" "$VENV/requirements.lock.txt"

# The image sets UV_COMPILE_BYTECODE=1 for its own build. On a shared cluster filesystem,
# precompiling ~170 packages can exceed uv's 60 s per-file timeout; Python compiles each module
# on first import instead.
step "Installing $(wc -l < "$VENV/requirements.lock.txt") pinned packages (--no-deps)"
in_sif env VIRTUAL_ENV="$VENV" UV_COMPILE_BYTECODE=0 /opt/uv/uv pip install -q --no-deps -r "$VENV/requirements.lock.txt"
step "Installing the project editable${EDITABLE:+ and the local clones}"
in_sif env VIRTUAL_ENV="$VENV" UV_COMPILE_BYTECODE=0 /opt/uv/uv pip install -q --no-deps --reinstall \
  "${EDITABLE[@]}" -e "$PROJECT"
echo "$MODE" > "$VENV/SETUP_MODE"

# ---------------------------------------------------------------------------------------------
# 4. ml-submit helper, .env and cluster profile.
# ---------------------------------------------------------------------------------------------
if [[ "$INSTALL_SUBMIT" == "1" ]]; then
  SUBMIT_SRC=""
  if [[ -n "${DEV_BY_NAME[ml-core]:-}" ]]; then
    SUBMIT_SRC="${DEV_BY_NAME[ml-core]}/containers/submit_slurm.sh"
  elif [[ -f "$PROJECT/.deps/ml-core/containers/submit_slurm.sh" ]]; then
    SUBMIT_SRC="$PROJECT/.deps/ml-core/containers/submit_slurm.sh"
  fi
  mkdir -p "$BIN_DIR"
  if [[ -n "$SUBMIT_SRC" && -f "$SUBMIT_SRC" ]]; then
    install -m 0755 "$SUBMIT_SRC" "$BIN_DIR/ml-submit"
  else
    SUBMIT_SRC="the image"
    in_sif cat /opt/ml/containers/submit_slurm.sh > "$BIN_DIR/ml-submit"
    chmod 0755 "$BIN_DIR/ml-submit"
  fi
  step "Installed $BIN_DIR/ml-submit (from $SUBMIT_SRC)"
  case ":$PATH:" in *":$BIN_DIR:"*) ;; *) echo "    Note: $BIN_DIR is not on PATH; add it in ~/.bashrc." ;; esac
fi

if [[ ! -f "$PROJECT/.env" && -f "$PROJECT/.env.example" ]]; then
  cp "$PROJECT/.env.example" "$PROJECT/.env"
  step "Created .env from .env.example (check ML_DATA_ROOT / ML_RUNS_DIR)"
fi
# submit_slurm.sh and the cluster profiles read ML_PYTHON_BIN; point it at this venv.
touch "$PROJECT/.env"
if grep -q '^ML_PYTHON_BIN=' "$PROJECT/.env"; then
  sed -i "s#^ML_PYTHON_BIN=.*#ML_PYTHON_BIN=$VENV/bin/python3#" "$PROJECT/.env"
else
  echo "ML_PYTHON_BIN=$VENV/bin/python3" >> "$PROJECT/.env"
fi

if [[ -n "$CLUSTER" ]]; then
  PROFILE="$PROJECT/configs/cluster/$CLUSTER.yaml"
  TEMPLATE="$PROJECT/configs/cluster/example.yaml.template"
  if [[ -f "$PROFILE" ]]; then
    step "Keeping existing configs/cluster/$CLUSTER.yaml"
  elif [[ -f "$TEMPLATE" ]]; then
    sed -e "s#^  name: .*#  name: $CLUSTER#" \
        -e "s#^    container: .*#    container: $SIF#" \
        "$TEMPLATE" > "$PROFILE"
    step "Wrote configs/cluster/$CLUSTER.yaml: set partition (and account) before submitting"
  else
    echo "Warning: no configs/cluster/example.yaml.template; profile not written." >&2
  fi
fi

# ---------------------------------------------------------------------------------------------
# 5. Check: import every git/editable package and print where it comes from.
# ---------------------------------------------------------------------------------------------
step "Checking imports inside the image"
GPU_FLAG=()
command -v nvidia-smi >/dev/null 2>&1 && GPU_FLAG=(--nv)
command -v rocm-smi >/dev/null 2>&1 && GPU_FLAG=(--rocm)
"$RUNTIME" exec "${GPU_FLAG[@]}" "${BINDS[@]}" "$SIF" "$VENV/bin/python3" - "$VENV" <<'PY'
import importlib
import importlib.metadata as md
import json
import sys
from pathlib import Path

import torch

print(f"    torch {torch.__version__}  cuda={torch.version.cuda}  "
      f"hip={getattr(torch.version, 'hip', None)}  gpu_visible={torch.cuda.is_available()}")
venv = Path(sys.argv[1]).resolve()
failed = False
for dist in sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower()):
    if venv not in Path(str(dist.locate_file(""))).resolve().parents and \
            Path(str(dist.locate_file(""))).resolve() != venv:
        continue  # inherited from the image
    src = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = src.get("vcs_info", {}).get("commit_id")
    editable = src.get("dir_info", {}).get("editable", False)
    if not commit and not editable:
        continue  # registry package
    tops = (dist.read_text("top_level.txt") or "").split()
    if not tops:
        tops = sorted({f.parts[0] for f in (dist.files or [])
                       if len(f.parts) > 1 and f.parts[1] == "__init__.py"})
    if not tops:  # editable installs only list a .pth file
        tops = [dist.metadata["Name"].replace("-", "_")]
    try:
        for t in tops:
            importlib.import_module(t)
        status = "ok"
    except Exception as e:  # noqa: BLE001
        status, failed = f"IMPORT FAILED: {e}", True
    how = f"commit {commit[:12]}" if commit else f"editable {src.get('url', '')[7:]}"
    print(f"    {dist.metadata['Name']:16s} {dist.version:10s} {how}  [{status}]")
sys.exit(1 if failed else 0)
PY

cat <<EOF

Done ($MODE mode). Next:
  1. Data under \$ML_DATA_ROOT (see the project's README).
  2. Dry run, then submit (drop hydra.launcher.dry_run=true):
       ml-submit $SIF experiment=<name> cluster=${CLUSTER:-<name>} hydra.launcher.dry_run=true
  Run this again after a \`git pull\` that changes uv.lock.
EOF
