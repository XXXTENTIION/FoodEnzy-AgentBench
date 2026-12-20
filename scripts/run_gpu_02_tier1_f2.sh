#!/usr/bin/env bash
#SBATCH --job-name=feab-02-tier1f2
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/f2_tier1/logs/02_tier1_f2_%j.out
#SBATCH --error=results/f2_tier1/logs/02_tier1_f2_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/public/home/zhouzc/.cache/torch
export HF_HOME=/public/home/zhouzc/.cache/huggingface
export PYTHONUNBUFFERED=1

JOB_TMP="/tmp/feab_02_${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
export FEAB_SCRATCH_DIR="$JOB_TMP"

echo "[02-f2] job=${SLURM_JOB_ID:-none} host=$(hostname) node=${SLURM_NODELIST:-none} start=$(date -Iseconds)"
rm -f results/f2_tier1/scores_esm2_layer_*.parquet results/f2_tier1/scores_esm2_layer_*.tsv

/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s -c "
import os, pandas as pd
sc = os.environ['FEAB_SCRATCH_DIR']
pd.read_parquet('data/curated/layer_a_proteingym_dms.parquet').to_csv(f'{sc}/layer_a.tsv', sep='\t', index=False)
pd.read_parquet('data/curated/foodenzy_db_v1.parquet').to_csv(f'{sc}/layer_b.tsv', sep='\t', index=False)
print('[02-f2] Bridged frozen parquets to /tmp TSV')
"

/public/home/zhouzc/.conda/envs/foodlysinmine_ml/bin/python -s scripts/02a_score_esm2_f2.py
/public/software/anaconda3/envs/ESM-Ezy/bin/python scripts/02b_score_esmc_stabilityarc_evidgnn_f2.py
/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/verify_metrics_from_predictions.py
echo "[02-f2] DONE $(date -Iseconds)"
