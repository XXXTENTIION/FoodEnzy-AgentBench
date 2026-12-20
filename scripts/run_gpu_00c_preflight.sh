#!/usr/bin/env bash
#SBATCH --job-name=feab-00c-gpupre
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=results/phase0_preflight/logs/00c_preflight_gpu_%j.out
#SBATCH --error=results/phase0_preflight/logs/00c_preflight_gpu_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/public/home/zhouzc/.cache/torch
export HF_HOME=/public/home/zhouzc/.cache/huggingface
export PYTHONUNBUFFERED=1

JOB_TMP="/tmp/feab_00c_${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
export FEAB_SCRATCH_DIR="$JOB_TMP"

echo "[00c] job=${SLURM_JOB_ID:-none} host=$(hostname) node=${SLURM_NODELIST:-none} start=$(date -Iseconds)"
/public/software/anaconda3/envs/ESM-Ezy/bin/python scripts/00c_preflight_gpu.py
echo "[00c] DONE $(date -Iseconds)"
