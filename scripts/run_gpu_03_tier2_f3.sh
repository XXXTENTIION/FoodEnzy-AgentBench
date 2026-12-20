#!/usr/bin/env bash
#SBATCH --job-name=feab-03-tier2f3
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/f3_tier2/logs/03_tier2_f3_%j.out
#SBATCH --error=results/f3_tier2/logs/03_tier2_f3_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/public/home/zhouzc/.cache/torch
export HF_HOME=/public/home/zhouzc/.cache/huggingface
export PATH="/public/home/zhouzc/.conda/envs/foodlysinmine_bio/bin:$PATH"
export PYTHONUNBUFFERED=1

echo "[03-f3] job=${SLURM_JOB_ID:-none} host=$(hostname) node=${SLURM_NODELIST:-none} start=$(date -Iseconds)"
/public/home/zhouzc/.conda/envs/foodlysinmine_ml/bin/python -s scripts/03a_run_f3_metaprefix_and_baselines.py
/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/03b_audit_f3_and_gate2.py
echo "[03-f3] DONE $(date -Iseconds)"
