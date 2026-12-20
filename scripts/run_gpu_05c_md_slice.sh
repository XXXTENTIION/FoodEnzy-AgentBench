#!/usr/bin/env bash
#SBATCH --job-name=feab-05c-md
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=results/f4_f6_full/logs/05c_md_%j.out
#SBATCH --error=results/f4_f6_full/logs/05c_md_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

cleanup() {
  rm -rf "/tmp/feab_f5md_${SLURM_JOB_ID:-$$}" || true
}
trap cleanup EXIT

module purge >/dev/null 2>&1 || true
module load amber24
export PATH="/public/software/anaconda3/envs/gmxMMPBSA/bin:$PATH"

echo "[05c-md] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds) args=$*"
/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/05c_run_f5_full_matrix_md.py "$@"
echo "[05c-md] DONE $(date -Iseconds)"
