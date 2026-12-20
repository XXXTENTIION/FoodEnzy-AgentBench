#!/usr/bin/env bash
#SBATCH --job-name=feab-07-f8oss
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=results/f8_showcase/logs/07_f8_%j.out
#SBATCH --error=results/f8_showcase/logs/07_f8_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
PY=/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python

echo "[07-f8] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
"$PY" -s scripts/07a_run_f8_three_target_showcase.py
"$PY" -s scripts/07b_openmm_portable_repro_smoke.py
echo "[07-f8] DONE $(date -Iseconds)"
