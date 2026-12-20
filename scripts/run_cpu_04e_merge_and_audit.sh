#!/usr/bin/env bash
#SBATCH --job-name=feab-04e-audit
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=results/pilot_gate3/logs/04e_audit_%j.out
#SBATCH --error=results/pilot_gate3/logs/04e_audit_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
PY=/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python

echo "[04e] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
"$PY" -s scripts/04c_run_pilot_matrix_md.py --merge-only
"$PY" -s scripts/04d_run_pilot_xtb_and_orca.py --mode merge
"$PY" -s scripts/04e_audit_gate3_pilot.py
echo "[04e] DONE $(date -Iseconds)"
