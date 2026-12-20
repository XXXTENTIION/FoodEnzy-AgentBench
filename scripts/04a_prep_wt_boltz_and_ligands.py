#!/usr/bin/env python3
"""Prepare 2 WT Holo Boltz-2 YAMLs (for MSA seeding) and generate 3D RDKit SDFs for GAFF2/AM1-BCC parameterization."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]

# Deprotonated MurNAc carboxylate NAG-NAM (dominant form at pH 3.5-7.0, pKa ~3.1, formal charge -1)
NAG_NAM_DEPROT_SMILES = "CC(=O)N[C@@H]1[C@H](O[C@H]2[C@H](O[C@@H](C)C(=O)[O-])[C@@H](NC(C)=O)[C@H](O)O[C@@H]2CO)O[C@@H](CO)[C@H](O)[C@H]1O"
# Neutral L-lactic acid (HLA, charge 0) & anionic L-lactate (LAC, charge -1)
LACTIC_NEUT_SMILES = "C[C@@H](O)C(=O)O"
LACTATE_ANION_SMILES = "C[C@@H](O)C(=O)[O-]"


def write_3d_sdf(smiles: str, out_sdf: Path, name: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"Bad SMILES for {name}"
    chg = Chem.GetFormalCharge(mol)
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    rc = AllChem.EmbedMolecule(mol, params)
    assert rc == 0, f"ETKDGv3 embed failed for {name}"
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    mol.SetProp("_Name", name)
    w = Chem.SDWriter(str(out_sdf))
    w.write(mol)
    w.close()
    return chg


def main() -> None:
    pilot = pd.read_parquet(ROOT / "results/pilot_gate3/pilot30_panel.parquet")
    wt_t4 = pilot.loc[pilot["uniprot_id"] == "P00720", "wt_sequence"].iloc[0]
    wt_hewl_full = pilot.loc[pilot["uniprot_id"] == "P00698", "wt_sequence"].iloc[0]
    wt_hewl = wt_hewl_full[18:]  # 129-aa mature chain (Glu35, Asp52, 4 disulfides)

    wt_dir = ROOT / "data/boltz2/pilot_wt_seed"
    wt_dir.mkdir(parents=True, exist_ok=True)
    for tag, seq in [("P00720_WT_holo", wt_t4), ("P00698_WT_holo", wt_hewl)]:
        yml = (
            "version: 1\n"
            "sequences:\n"
            "  - protein:\n"
            "      id: A\n"
            f"      sequence: {seq}\n"
            "  - ligand:\n"
            "      id: B\n"
            f"      smiles: '{NAG_NAM_DEPROT_SMILES}'\n"
            "properties:\n"
            "  - affinity:\n"
            "      binder: B\n"
        )
        (wt_dir / f"{tag}.yaml").write_text(yml, encoding="utf-8")
        print(f"[04a] Wrote Boltz-2 WT seed YAML: {wt_dir / (tag + '.yaml')} (len={len(seq)})")

    lig_dir = ROOT / "data/md_trajectories/ligand_params"
    lig_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for resname, sm in [
        ("LIG", NAG_NAM_DEPROT_SMILES),
        ("HLA", LACTIC_NEUT_SMILES),
        ("LAC", LACTATE_ANION_SMILES),
    ]:
        sdf = lig_dir / f"{resname}.sdf"
        chg = write_3d_sdf(sm, sdf, resname)
        meta[resname] = {"smiles": sm, "formal_charge": chg, "sdf": str(sdf)}
        print(f"[04a] Wrote 3D SDF {sdf} (charge={chg})")
    (lig_dir / "ligands_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
