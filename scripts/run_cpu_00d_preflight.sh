#!/usr/bin/env bash
#SBATCH --job-name=feab-00d-cpupre
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=results/phase0_preflight/logs/00d_preflight_cpu_%j.out
#SBATCH --error=results/phase0_preflight/logs/00d_preflight_cpu_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
source /etc/profile.d/modules.sh 2>/dev/null || true
module load orca-5.0.4
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OMP_STACKSIZE="4G"
ulimit -s unlimited || true
export PYTHONUNBUFFERED=1

JOB_TMP="/tmp/feab_00d_${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
export FEAB_SCRATCH_DIR="$JOB_TMP"

echo "[00d] job=${SLURM_JOB_ID:-none} host=$(hostname) cpus=$OMP_NUM_THREADS start=$(date -Iseconds)"
/public/software/anaconda3/envs/ESM-Ezy/bin/python scripts/00d_preflight_cpu_xtb_orca.py
echo "[00d] DONE $(date -Iseconds)"
