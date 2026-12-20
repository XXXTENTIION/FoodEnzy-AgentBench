#!/usr/bin/env bash
#SBATCH --job-name=feab-01-curate
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/f1_curation/logs/01_curate_split_%j.out
#SBATCH --error=results/f1_curation/logs/01_curate_split_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export PYTHON_BIN="/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python"
export PATH="/public/home/zhouzc/.conda/envs/foodlysinmine_bio/bin:$PATH"
export PYTHONUNBUFFERED=1

JOB_TMP="/tmp/feab_01_${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT

echo "[01] job=${SLURM_JOB_ID:-none} host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-12} start=$(date -Iseconds)"
"$PYTHON_BIN" -s scripts/01b_curate_and_split.py --scratch-dir "$JOB_TMP" --threads "${SLURM_CPUS_PER_TASK:-12}"
"$PYTHON_BIN" -s scripts/validate_splits.py --scratch-dir "$JOB_TMP" --threads "${SLURM_CPUS_PER_TASK:-12}"
echo "[01] DONE $(date -Iseconds)"
