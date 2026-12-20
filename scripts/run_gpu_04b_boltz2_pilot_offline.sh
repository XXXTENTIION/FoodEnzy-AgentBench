#!/usr/bin/env bash
#SBATCH --job-name=feab-04b-boltz2
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/pilot_gate3/logs/04b_boltz2_pilot_%j.out
#SBATCH --error=results/pilot_gate3/logs/04b_boltz2_pilot_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
BOLTZ_PY=/public/software/anaconda3/envs/boltz2/bin/python
BOLTZ_BIN=/public/software/anaconda3/envs/boltz2/bin/boltz

echo "[04b-boltz2] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
rm -rf "$ROOT/data/boltz2/pilot_holo_out" "$ROOT/data/boltz2/pilot_apo_out"
mkdir -p "$ROOT/data/boltz2/pilot_holo_out" "$ROOT/data/boltz2/pilot_apo_out"

echo "[04b-boltz2] Pass 1/2: 25 Holo complexes (structure + affinity)"
"$BOLTZ_PY" -I "$BOLTZ_BIN" predict "$ROOT/data/boltz2/pilot_holo_yamls" \
  --model boltz2 --accelerator gpu --devices 1 \
  --no_kernels --diffusion_samples 1 --recycling_steps 3 \
  --preprocessing-threads 1 --num_workers 2 \
  --cache /public/home/zhouzc/.cache/boltz \
  --out_dir "$ROOT/data/boltz2/pilot_holo_out"

echo "[04b-boltz2] Pass 2/2: 25 Apo structures (induced-fit reference)"
"$BOLTZ_PY" -I "$BOLTZ_BIN" predict "$ROOT/data/boltz2/pilot_apo_yamls" \
  --model boltz2 --accelerator gpu --devices 1 \
  --no_kernels --diffusion_samples 1 --recycling_steps 3 \
  --preprocessing-threads 1 --num_workers 2 \
  --cache /public/home/zhouzc/.cache/boltz \
  --out_dir "$ROOT/data/boltz2/pilot_apo_out"

/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/04b_prep_and_eval_pilot_boltz2.py \
  --mode eval \
  --holo-root "$ROOT/data/boltz2/pilot_holo_out" \
  --apo-root "$ROOT/data/boltz2/pilot_apo_out"
echo "[04b-boltz2] DONE $(date -Iseconds)"
