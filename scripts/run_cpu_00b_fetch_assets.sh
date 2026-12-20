#!/usr/bin/env bash
#SBATCH --job-name=feab-00b-fetch
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=results/phase0_preflight/logs/00b_fetch_assets_%j.out
#SBATCH --error=results/phase0_preflight/logs/00b_fetch_assets_%j.err

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
export PYTHON_BIN="/public/home/zhouzc/.conda/envs/foodlysinmine_ml/bin/python"
export PYTHONUNBUFFERED=1

echo "[00b] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
"$PYTHON_BIN" scripts/00b_fetch_third_party_and_weights.py
echo "[00b] DONE $(date -Iseconds)"
