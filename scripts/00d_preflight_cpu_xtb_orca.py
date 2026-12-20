#!/usr/bin/env python3
"""Gate 0 CPU Preflight on ncucpu: bio CLI, foodenzy_phys, GFN2-xTB scan & ORCA 5.0.4 r2SCAN-3c smoke."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foodenzy_bench.project_config import (
    DEFAULT_AMBER24_BIN,
    DEFAULT_BIO_CLI_BIN,
    DEFAULT_ORCA_BIN,
    DEFAULT_PACKMOL_BIN,
    DEFAULT_PHYS_PY,
    resolve_paths,
)


def main() -> None:
    paths = resolve_paths()
    scratch = Path(os.environ.get("FEAB_SCRATCH_DIR", tempfile.gettempdir()))
    scratch.mkdir(parents=True, exist_ok=True)
    nprocs = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))

    out: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "cpus": nprocs,
        "checks": {},
    }

    # 1. Bio CLI & Amber/Packmol binaries
    bio_bins = ["mmseqs", "hmmsearch", "diamond", "foldseek", "mkdssp", "cd-hit"]
    out["checks"]["bio_cli"] = {
        b: {"available": (DEFAULT_BIO_CLI_BIN / b).is_file(), "path": str(DEFAULT_BIO_CLI_BIN / b)}
        for b in bio_bins
    }
    out["checks"]["amber24_and_packmol"] = {
        "tleap": (DEFAULT_AMBER24_BIN / "tleap").is_file(),
        "antechamber": (DEFAULT_AMBER24_BIN / "antechamber").is_file(),
        "parmchk2": (DEFAULT_AMBER24_BIN / "parmchk2").is_file(),
        "cpptraj": (DEFAULT_AMBER24_BIN / "cpptraj").is_file(),
        "packmol": DEFAULT_PACKMOL_BIN.is_file(),
        "orca": DEFAULT_ORCA_BIN.is_file(),
    }

    # 2. foodenzy_phys imports + GFN2-xTB proton-transfer smoke scan (formic acid + water)
    xtb_bin = DEFAULT_PHYS_PY.parent / "xtb"
    if DEFAULT_PHYS_PY.is_file() and xtb_bin.is_file():
        imp = subprocess.run(
            [str(DEFAULT_PHYS_PY), "-s", "-c", "import json, openmm, pdbfixer, rdkit, mdtraj, MDAnalysis, propka, pyarrow, pydantic, jsonschema, peft, einops; print(json.dumps({\"openmm\": openmm.__version__, \"rdkit\": rdkit.__version__, \"mdtraj\": mdtraj.__version__, \"MDAnalysis\": MDAnalysis.__version__, \"pydantic\": pydantic.__version__}))"],
            capture_output=True, text=True, timeout=60,
        )
        out["checks"]["foodenzy_phys_imports"] = (
            {"status": "PASS", **json.loads(imp.stdout.strip().splitlines()[-1])}
            if imp.returncode == 0 else {"status": "FAIL", "stderr": imp.stderr[-600:]}
        )

        # Tiny proton-transfer smoke test: HCOOH + H2O (8 atoms, neutral singlet) with GFN2-xTB --alpb water + 5-step scan
        xtb_dir = scratch / "xtb_smoke"
        xtb_dir.mkdir(parents=True, exist_ok=True)
        xyz = (
            "8\n"
            "formic acid + water proton transfer smoke\n"
            "C   0.0000   0.0000   0.0000\n"
            "O   0.0000   1.2200   0.0000\n"
            "O   1.1800  -0.6500   0.0000\n"
            "H  -0.9600  -0.5200   0.0000\n"
            "H   1.9200   0.0000   0.0000\n"
            "O   3.4500   0.6000   0.0000\n"
            "H   3.9500   0.2500   0.7600\n"
            "H   3.9500   0.2500  -0.7600\n"
        )
        (xtb_dir / "cluster.xyz").write_text(xyz, encoding="utf-8")
        (xtb_dir / "xcontrol").write_text(
            "$constrain\n"
            "  force constant=0.5\n"
            "  distance: 5, 6, auto\n"
            "$end\n"
            "$scan\n"
            "  1: 1.80, 1.05, 5\n"
            "$end\n",
            encoding="utf-8",
        )
        t0 = time.time()
        p_xtb = subprocess.run(
            [str(xtb_bin), "cluster.xyz", "--gfn", "2", "--alpb", "water", "--chrg", "0", "--uhf", "0", "--opt", "normal", "--input", "xcontrol"],
            cwd=xtb_dir, capture_output=True, text=True, timeout=180,
        )
        scan_exists = (xtb_dir / "xtbscan.log").is_file()
        out["checks"]["gfn2_xtb_scan_smoke"] = {
            "status": "PASS" if (p_xtb.returncode == 0 and scan_exists) else "FAIL",
            "elapsed_sec": round(time.time() - t0, 2),
            "returncode": p_xtb.returncode,
            "xtbscan_log_exists": scan_exists,
            "stdout_tail": p_xtb.stdout[-400:],
            "stderr_tail": p_xtb.stderr[-300:],
        }
    else:
        out["checks"]["foodenzy_phys_imports"] = {"status": "NOT_RUN", "reason": "foodenzy_phys env not built yet"}
        out["checks"]["gfn2_xtb_scan_smoke"] = {"status": "NOT_RUN", "reason": "xtb not installed yet"}

    # 3. ORCA 5.0.4 r2SCAN-3c CPCM(Water) single-point smoke (serial 1-core to avoid MPI hiccups on tiny 8-atom test, or verify binary)
    if DEFAULT_ORCA_BIN.is_file():
        orca_dir = scratch / "orca_smoke"
        orca_dir.mkdir(parents=True, exist_ok=True)
        (orca_dir / "sp.inp").write_text(
            "! r2SCAN-3c CPCM(Water) TightSCF\n"
            "* xyz 0 1\n"
            "C   0.0000   0.0000   0.0000\n"
            "O   0.0000   1.2200   0.0000\n"
            "O   1.1800  -0.6500   0.0000\n"
            "H  -0.9600  -0.5200   0.0000\n"
            "H   1.9200   0.0000   0.0000\n"
            "O   3.4500   0.6000   0.0000\n"
            "H   3.9500   0.2500   0.7600\n"
            "H   3.9500   0.2500  -0.7600\n"
            "*\n",
            encoding="utf-8",
        )
        t0 = time.time()
        p_orca = subprocess.run([str(DEFAULT_ORCA_BIN), "sp.inp"], cwd=orca_dir, capture_output=True, text=True, timeout=240)
        terminated = "ORCA TERMINATED NORMALLY" in p_orca.stdout
        energy = None
        for line in p_orca.stdout.splitlines():
            if "FINAL SINGLE POINT ENERGY" in line:
                try:
                    energy = float(line.split()[-1])
                except ValueError:
                    pass
        out["checks"]["orca_r2scan3c_smoke"] = {
            "status": "PASS" if (p_orca.returncode == 0 and terminated and energy is not None) else "FAIL",
            "elapsed_sec": round(time.time() - t0, 2),
            "returncode": p_orca.returncode,
            "final_sp_energy_Eh": energy,
            "stderr_tail": p_orca.stderr[-300:],
        }
    else:
        out["checks"]["orca_r2scan3c_smoke"] = {"status": "NOT_RUN", "reason": "orca binary missing"}

    dest = paths.results_dir / "phase0_preflight" / "cpu_preflight.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[00d] Wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
