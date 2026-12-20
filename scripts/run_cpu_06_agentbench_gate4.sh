#!/usr/bin/env bash
#SBATCH --job-name=feab-06-gate4
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=results/f7_agent/logs/06_gate4_%j.out
#SBATCH --error=results/f7_agent/logs/06_gate4_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
PY=/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python

echo "[06-gate4] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
"$PY" -s scripts/06a_run_agentbench_f7.py
"$PY" -s scripts/verify_metrics_from_predictions.py
"$PY" -s scripts/audit_agent_claims.py
echo "[06-gate4] DONE $(date -Iseconds)"
