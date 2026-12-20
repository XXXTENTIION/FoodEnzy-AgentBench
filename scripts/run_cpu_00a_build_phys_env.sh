#!/usr/bin/env bash
#SBATCH --job-name=feab-00a-physenv
#SBATCH --partition=ncucpu
#SBATCH --exclude=ncucpu-c5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=results/phase0_preflight/logs/00a_build_phys_env_%j.out
#SBATCH --error=results/phase0_preflight/logs/00a_build_phys_env_%j.err

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Bypass broken login proxy 127.0.0.1:17890 (direct-first per AGENTS.md)
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

ENV_PREFIX="/public/home/zhouzc/.conda/envs/foodenzy_phys"
CONDA_BIN="/public/software/anaconda3/bin/conda"

echo "[00a] job=${SLURM_JOB_ID:-none} host=$(hostname) start=$(date -Iseconds)"
df -h /public/home/zhouzc /

# Verify direct connectivity to USTC conda-forge mirror
if ! curl --noproxy "*" -fsSI --connect-timeout 15 "https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json" >/dev/null 2>&1; then
    echo "[00a] Direct USTC mirror failed; trying fallback proxy 127.0.0.1:17891"
    export http_proxy="http://127.0.0.1:17891" https_proxy="http://127.0.0.1:17891"
    export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
fi

SOLVER_FLAG=""
if "$CONDA_BIN" create --help 2>&1 | grep -q -- "--solver"; then
    if "$CONDA_BIN" info 2>&1 | grep -qi "libmamba"; then
        SOLVER_FLAG="--solver=libmamba"
    fi
fi
echo "[00a] conda=$($CONDA_BIN --version) solver_flag=${SOLVER_FLAG:-default}"

if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    "$CONDA_BIN" create -y -p "$ENV_PREFIX" $SOLVER_FLAG \
        --override-channels \
        -c "https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge" \
        "python=3.11" \
        "xtb>=6.7.1" \
        "openmm>=8.1" \
        "cuda-version=12.1" \
        "pdbfixer" \
        "rdkit" \
        "mdtraj" \
        "mdanalysis" \
        "pyarrow" \
        "pydantic>=2.7" \
        "jsonschema" \
        "pytest" \
        "pyyaml" \
        "requests" \
        "scipy" \
        "numpy" \
        "pandas" \
        "pip"
else
    echo "[00a] Env already exists at $ENV_PREFIX; skipping conda create."
fi

# Install remaining lightweight pure-python packages via pip (direct Tsinghua mirror first, fallback PyPI)
PIP_BIN="$ENV_PREFIX/bin/pip"
"$PIP_BIN" install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple propka peft einops \
    || "$PIP_BIN" install --no-cache-dir propka peft einops

echo "[00a] Verifying installed binaries & Python imports..."
"$ENV_PREFIX/bin/xtb" --version | head -n 5
"$ENV_PREFIX/bin/python" - << 'PY'
import openmm, pdbfixer, rdkit, mdtraj, MDAnalysis, propka, pyarrow, pydantic, jsonschema, yaml, peft, einops
print("python_ok:", True)
print("openmm:", openmm.__version__, "platforms:", [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])
print("rdkit:", rdkit.__version__)
print("mdtraj:", mdtraj.__version__)
print("MDAnalysis:", MDAnalysis.__version__)
print("propka:", getattr(propka, "__version__", "ok"))
print("pydantic:", pydantic.__version__)
PY

du -sh "$ENV_PREFIX"
echo "[00a] DONE $(date -Iseconds)"
