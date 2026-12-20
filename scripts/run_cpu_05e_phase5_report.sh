#!/usr/bin/env bash
#SBATCH --job-name=feab-05e-rep
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=results/f4_f6_full/logs/05e_rep_%j.out
#SBATCH --error=results/f4_f6_full/logs/05e_rep_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
PY=/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python

echo "[05e] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
"$PY" -s scripts/05c_run_f5_full_matrix_md.py --merge-only
"$PY" -s scripts/05d_run_f6_full_xtb_and_orca.py --mode merge
"$PY" -s scripts/05e_consolidate_phase5_report.py
echo "[05e] DONE $(date -Iseconds)"
