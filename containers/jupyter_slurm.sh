#!/usr/bin/env bash
# Generic interactive JupyterLab job for cluster-side exploratory analysis.
# Requires a container built with `--target dev`.
#
# Override partition/account/container on the command line (never hardcode private info here):
#   sbatch --partition=<part> --account=<acct> --gres=gpu:1 \
#     --export=ALL,CONTAINER=containers/ml-cu126-dev.sif,GPU_FLAG=--nv \
#     containers/jupyter_slurm.sh

#SBATCH --job-name=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/jupyter_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

CONTAINER="${CONTAINER:?Set CONTAINER=/path/to/dev.sif}"
GPU_FLAG="${GPU_FLAG:---nv}"
PORT="${PORT:-8888}"
RUNTIME="${SINGULARITY_BIN:-$(command -v apptainer || command -v singularity)}"

echo "SSH tunnel from your workstation:"
echo "  ssh -N -L ${PORT}:$(hostname):${PORT} ${USER}@${SLURM_SUBMIT_HOST:-<login-host>}"
echo "Then open the token URL printed below."

"$RUNTIME" exec $GPU_FLAG ${SINGULARITY_BINDS:-} --env PYTHONPATH="$PWD" "$CONTAINER" \
  /opt/ml/bin/jupyter lab --no-browser --ip=0.0.0.0 --port="$PORT"
