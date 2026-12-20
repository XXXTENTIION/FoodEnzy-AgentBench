#!/usr/bin/env bash
#SBATCH --job-name=feab-05d-qm
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=results/f4_f6_full/logs/05d_qm_%j.out
#SBATCH --error=results/f4_f6_full/logs/05d_qm_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"

cleanup() {
  rm -rf "/tmp/feab_f6xtb_${SLURM_JOB_ID:-$$}" "/tmp/feab_f6orca_${SLURM_JOB_ID:-$$}" || true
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

echo "[05d-qm] job=${SLURM_JOB_ID:-none} host=$(hostname) cpus=$OMP_NUM_THREADS start=$(date -Iseconds) args=$*"
/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/05d_run_f6_full_xtb_and_orca.py "$@"
echo "[05d-qm] DONE $(date -Iseconds)"
