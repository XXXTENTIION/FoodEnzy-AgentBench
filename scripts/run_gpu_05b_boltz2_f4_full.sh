#!/usr/bin/env bash
#SBATCH --job-name=feab-05b-f4full
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=results/f4_f6_full/logs/05b_f4full_%j.out
#SBATCH --error=results/f4_f6_full/logs/05b_f4full_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
BOLTZ_PY=/public/software/anaconda3/envs/boltz2/bin/python
BOLTZ_BIN=/public/software/anaconda3/envs/boltz2/bin/boltz

echo "[05b-f4full] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
rm -rf "$ROOT/data/boltz2/f4_full_holo_out" "$ROOT/data/boltz2/f4_full_apo_out"
mkdir -p "$ROOT/data/boltz2/f4_full_holo_out" "$ROOT/data/boltz2/f4_full_apo_out"

echo "[05b-f4full] Pass 1/2: 130 NEW Holo complexes (structure + affinity)"
"$BOLTZ_PY" -I "$BOLTZ_BIN" predict "$ROOT/data/boltz2/f4_full_holo_yamls" \
  --model boltz2 --accelerator gpu --devices 1 \
  --no_kernels --diffusion_samples 1 --recycling_steps 3 \
  --preprocessing-threads 1 --num_workers 2 \
  --cache /public/home/zhouzc/.cache/boltz \
  --out_dir "$ROOT/data/boltz2/f4_full_holo_out"

echo "[05b-f4full] Pass 2/2: 130 NEW Apo structures (induced-fit reference)"
"$BOLTZ_PY" -I "$BOLTZ_BIN" predict "$ROOT/data/boltz2/f4_full_apo_yamls" \
  --model boltz2 --accelerator gpu --devices 1 \
  --no_kernels --diffusion_samples 1 --recycling_steps 3 \
  --preprocessing-threads 1 --num_workers 2 \
  --cache /public/home/zhouzc/.cache/boltz \
  --out_dir "$ROOT/data/boltz2/f4_full_apo_out"

/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/05b_prep_and_eval_f4_full_boltz2.py \
  --mode eval \
  --holo-root "$ROOT/data/boltz2/f4_full_holo_out" \
  --apo-root "$ROOT/data/boltz2/f4_full_apo_out"
echo "[05b-f4full] DONE $(date -Iseconds)"
