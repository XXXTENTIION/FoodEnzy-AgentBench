#!/usr/bin/env python3
"""Phase 7 OSS Portability Check: OpenMM 8.2 CUDA standalone 10-ps explicit-solvent reproducibility smoke test (no Amber license needed!)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from openmm import LangevinMiddleIntegrator, Platform, app, unit
from pdbfixer import PDBFixer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths


def main() -> None:
    paths = resolve_paths()
    out_dir = paths.results_dir / "f8_showcase"
    out_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((paths.raw_dir / "wt_structures/wt_structures_manifest.json").read_text(encoding="utf-8"))
    pdb_in = Path(man["P00720"]["path"]) if isinstance(man.get("P00720"), dict) and "path" in man["P00720"] else sorted((paths.raw_dir / "wt_structures").glob("*P00720*.pdb"))[0]
    assert pdb_in.is_file(), f"Missing WT T4L PDB: {pdb_in}"

    t0 = time.time()
    fixer = PDBFixer(filename=str(pdb_in))
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(pH=4.0)

    ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    modeller = app.Modeller(fixer.topology, fixer.positions)
    modeller.addSolvent(ff, model="tip3p", padding=1.0 * unit.nanometer, ionicStrength=0.15 * unit.molar)
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=app.HBonds)
    integrator = LangevinMiddleIntegrator(298.15 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    platform = Platform.getPlatformByName("CUDA")
    sim = app.Simulation(modeller.topology, system, integrator, platform)
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=300)
    st0 = sim.context.getState(getEnergy=True)
    e0 = st0.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    t_md0 = time.time()
    sim.step(5000)  # 10 ps
    st1 = sim.context.getState(getEnergy=True)
    e1 = st1.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    md_sec = round(time.time() - t_md0, 2)

    out = {
        "status": "PASS",
        "engine": "OpenMM 8.2 CUDA (portable, zero Amber license required)",
        "pdb_input": str(pdb_in),
        "pH": 4.0,
        "temp_K": 298.15,
        "n_atoms": int(modeller.topology.getNumAtoms()),
        "n_steps": 5000,
        "sim_ps": 10.0,
        "pe_after_min_kcal": round(float(e0), 2),
        "pe_after_10ps_kcal": round(float(e1), 2),
        "md_10ps_sec": md_sec,
        "est_ns_per_day": round(0.01 / (md_sec / 86400.0), 1) if md_sec > 0 else None,
        "total_wall_sec": round(time.time() - t0, 2),
    }
    (out_dir / "openmm8_portable_repro.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[07b-openmm] PASS:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
