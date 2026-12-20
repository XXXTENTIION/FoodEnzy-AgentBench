#!/usr/bin/env bash
#SBATCH --job-name=feab-05b-apo
#SBATCH --partition=ncugpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=results/f4_f6_full/logs/05b_apo_%j.out
#SBATCH --error=results/f4_f6_full/logs/05b_apo_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
export FEAB_PROJECT_ROOT="$ROOT"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
BOLTZ_PY=/public/software/anaconda3/envs/boltz2/bin/python
BOLTZ_BIN=/public/software/anaconda3/envs/boltz2/bin/boltz

echo "[05b-apo] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
rm -rf "$ROOT/data/boltz2/f4_full_apo_out" "$ROOT/data/boltz2/f4_apo_c1" "$ROOT/data/boltz2/f4_apo_c2"
mkdir -p "$ROOT/data/boltz2/f4_full_apo_out/predictions" "$ROOT/data/boltz2/f4_apo_c1" "$ROOT/data/boltz2/f4_apo_c2"

i=0
for f in $(ls "$ROOT/data/boltz2/f4_full_apo_yamls"/*.yaml | sort); do
  if [ "$i" -lt 65 ]; then cp "$f" "$ROOT/data/boltz2/f4_apo_c1/"; else cp "$f" "$ROOT/data/boltz2/f4_apo_c2/"; fi
  i=$((i+1))
done
echo "[05b-apo] Split $i Apo YAMLs into 65 + $((i-65))"

for chunk in c1 c2; do
  echo "[05b-apo] Running Apo chunk $chunk ($(date -Iseconds))"
  "$BOLTZ_PY" -I "$BOLTZ_BIN" predict "$ROOT/data/boltz2/f4_apo_${chunk}" \
    --model boltz2 --accelerator gpu --devices 1 \
    --no_kernels --diffusion_samples 1 --recycling_steps 3 \
    --preprocessing-threads 1 --num_workers 0 \
    --cache /public/home/zhouzc/.cache/boltz \
    --out_dir "$ROOT/data/boltz2/f4_full_apo_out/run_${chunk}"
  cp -r "$ROOT/data/boltz2/f4_full_apo_out/run_${chunk}"/boltz_results_*/predictions/* "$ROOT/data/boltz2/f4_full_apo_out/predictions/"
done
echo "[05b-apo] Total Apo CIFs: $(find "$ROOT/data/boltz2/f4_full_apo_out/predictions" -name '*_model_0.cif' | wc -l) / 130"

/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/python -s scripts/05b_prep_and_eval_f4_full_boltz2.py \
  --mode eval \
  --holo-root "$ROOT/data/boltz2/f4_full_holo_out" \
  --apo-root "$ROOT/data/boltz2/f4_full_apo_out"
echo "[05b-apo] DONE $(date -Iseconds)"
