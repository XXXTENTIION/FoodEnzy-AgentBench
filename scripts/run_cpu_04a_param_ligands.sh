#!/usr/bin/env bash
#SBATCH --job-name=feab-04a-ligpar
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=results/pilot_gate3/logs/04a_param_ligands_%j.out
#SBATCH --error=results/pilot_gate3/logs/04a_param_ligands_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
source /etc/profile.d/modules.sh 2>/dev/null || true
module load amber24

JOB_TMP="/tmp/feab_04a_${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT

LIG_DIR="$ROOT/data/md_trajectories/ligand_params"
cd "$JOB_TMP"

echo "[04a-lig] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
for spec in "LIG|-1" "HLA|0" "LAC|-1"; do
  rn="${spec%%|*}"
  chg="${spec#*|}"
  echo "[04a-lig] Parameterizing $rn (charge=$chg) with GAFF2 + AM1-BCC..."
  cp "$LIG_DIR/${rn}.sdf" "${rn}.sdf"
  antechamber -i "${rn}.sdf" -fi sdf -o "${rn}.mol2" -fo mol2 -c bcc -nc "$chg" -rn "$rn" -at gaff2 -pf y
  parmchk2 -i "${rn}.mol2" -f mol2 -o "${rn}.frcmod" -s gaff2
  # Also write a clean PDB for packmol!
  antechamber -i "${rn}.mol2" -fi mol2 -o "${rn}.pdb" -fo pdb -rn "$rn" -pf y
  cp "${rn}.mol2" "${rn}.frcmod" "${rn}.pdb" "$LIG_DIR/"
  echo "[04a-lig] OK $rn"
done
ls -lh "$LIG_DIR"
echo "[04a-lig] DONE $(date -Iseconds)"
