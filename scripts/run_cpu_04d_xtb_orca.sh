#!/usr/bin/env bash
#SBATCH --job-name=feab-04d-qm
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=results/pilot_gate3/logs/04d_qm_%j.out
#SBATCH --error=results/pilot_gate3/logs/04d_qm_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"

cleanup() {
  rm -rf "/tmp/feab_xtb_${SLURM_JOB_ID:-$$}" "/tmp/feab_orca_${SLURM_JOB_ID:-$$}" || true
}
trap cleanup EXIT

source /etc/profile.d/modules.sh 2>/dev/null || true
module load orca-5.0.4
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OMP_STACKSIZE="4G"
export OMPI_MCA_rmaps_base_oversubscribe=1
ulimit -s unlimited || true
export PYTHONUNBUFFERED=1

echo "[04d-qm] job=${SLURM_JOB_ID:-none} host=$(hostname) cpus=$OMP_NUM_THREADS start=$(date -Iseconds) args=$*"
/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/04d_run_pilot_xtb_and_orca.py "$@"
echo "[04d-qm] DONE $(date -Iseconds)"
