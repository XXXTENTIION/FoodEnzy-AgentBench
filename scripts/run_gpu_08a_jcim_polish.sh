#!/usr/bin/env bash
#SBATCH --job-name=feab-08a-jcim
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/f8_showcase/md_replicates/logs/08a_jcim_%j.out
#SBATCH --error=results/f8_showcase/md_replicates/logs/08a_jcim_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

cleanup() {
  rm -rf "/tmp/feab_rep_${SLURM_JOB_ID:-$$}" || true
}
trap cleanup EXIT

module purge >/dev/null 2>&1 || true
module load amber24
export PATH="/public/software/anaconda3/envs/gmxMMPBSA/bin:$PATH"

echo "[08a] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/08a_jcim_md3rep_and_chimera_holo.py
echo "[08a] DONE $(date -Iseconds)"
