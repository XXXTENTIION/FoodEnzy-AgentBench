#!/usr/bin/env python3
"""Stage 4.2 (F5 Pilot): Explicit Food-Matrix MD (PROPKA3 + packmol + Amber24 ff19SB/OPC/GAFF2 + MM-GBSA igb=8)."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
import propka.run as pk_run
from Bio.PDB import MMCIFParser, PDBIO, Select
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

PACKMOL_BIN = "/public/software/anaconda3/envs/gmxMMPBSA/bin/packmol"
CATALYTIC_DYAD = {
    "P00720": {"acid": 11, "base": 20, "name": "T4_Endolysin"},
    "P00698": {"acid": 35, "base": 52, "name": "HEWL_E1105"},
    "P61626": {"acid": 35, "base": 53, "name": "Human_Lysozyme"},
}
# Scissile beta-(1->4) glycosidic atoms in LIG.mol2 (verified 1-to-1 with Boltz-2 CIF order)
LIG_ANOMERIC_C = "C4"     # idx 5, NAG C1
LIG_GLYCOSIDIC_O = "O2"   # idx 6, bridging O4


def run_cmd(cmd: list[str] | str, cwd: Path, stdin_text: str | None = None, shell: bool = False, log_path: Path | None = None) -> subprocess.CompletedProcess:
    res = subprocess.run(
        cmd,
        cwd=str(cwd),
        input=stdin_text,
        text=True,
        capture_output=True,
        shell=shell,
        check=False,
    )
    if log_path is not None:
        log_path.write_text(f"CMD: {cmd}\nRC: {res.returncode}\n--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}\n", encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {cmd}\nSTDERR:\n{res.stderr[-1500:]}\nSTDOUT:\n{res.stdout[-1500:]}")
    return res


def load_mol2_heavy_names(mol2_path: Path) -> list[str]:
    names = []
    in_atom = False
    for ln in mol2_path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("@<TRIPOS>ATOM"):
            in_atom = True
            continue
        if ln.startswith("@<TRIPOS>"):
            in_atom = False
            continue
        if in_atom and ln.strip():
            parts = ln.split()
            if not parts[1].startswith("H"):
                names.append(parts[1])
    return names


def count_pdb_atoms(pdb_path: Path) -> int:
    return sum(1 for ln in pdb_path.read_text(encoding="utf-8").splitlines() if ln.startswith(("ATOM  ", "HETATM")))


def build_md_cases(paths) -> list[dict]:
    pilot = pd.read_parquet(paths.results_dir / "pilot_gate3/pilot30_panel.parquet")
    b2 = pd.read_parquet(paths.results_dir / "pilot_gate3/pilot_f4_boltz2_metrics.parquet")
    cif_map = {(r["uniprot_id"], r["mature_mutation_str"]): r["holo_cif"] for _, r in b2.iterrows()}

    cases: list[dict] = [
        {"case_id": "FEAB_WT_P00720_M0_Buffer", "record_id": "WT_P00720_M0", "uniprot_id": "P00720", "mature_mutation_str": "WT", "matrix_id": "M0_Buffer", "pH": 7.0, "temp_K": 298.15, "is_wt": True},
        {"case_id": "FEAB_WT_P00720_M1_AcidJuice", "record_id": "WT_P00720_M1", "uniprot_id": "P00720", "mature_mutation_str": "WT", "matrix_id": "M1_AcidJuice", "pH": 2.5, "temp_K": 298.15, "is_wt": True},
        {"case_id": "FEAB_WT_P00698_M0_Buffer", "record_id": "WT_P00698_M0", "uniprot_id": "P00698", "mature_mutation_str": "WT", "matrix_id": "M0_Buffer", "pH": 7.0, "temp_K": 298.15, "is_wt": True},
        {"case_id": "FEAB_WT_P00698_M1_AcidJuice", "record_id": "WT_P00698_M1", "uniprot_id": "P00698", "mature_mutation_str": "WT", "matrix_id": "M1_AcidJuice", "pH": 4.0, "temp_K": 298.15, "is_wt": True},
        {"case_id": "FEAB_WT_P00698_M4_ColdPasteur", "record_id": "WT_P00698_M4", "uniprot_id": "P00698", "mature_mutation_str": "WT", "matrix_id": "M4_ColdPasteur", "pH": 6.4, "temp_K": 338.15, "is_wt": True},
    ]
    for _, r in pilot.iterrows():
        ph_val = float(r["pH"]) if pd.notna(r["pH"]) else 7.0
        mid = str(r["matrix_id"])
        temp_k = 338.15 if mid == "M4_ColdPasteur" else 298.15
        cases.append({
            "case_id": str(r["record_id"]),
            "record_id": str(r["record_id"]),
            "uniprot_id": str(r["uniprot_id"]),
            "mature_mutation_str": str(r["mature_mutation_str"]),
            "matrix_id": mid,
            "pH": ph_val,
            "temp_K": temp_k,
            "is_wt": False,
        })
    for c in cases:
        key = (c["uniprot_id"], c["mature_mutation_str"])
        assert key in cif_map, f"Missing Boltz-2 Holo CIF for {key}"
        c["holo_cif"] = cif_map[key]
    return cases


def interp_profile(profile: list[tuple[float, float]], target_ph: float) -> float:
    xs = np.array([p[0] for p in profile], dtype=float)
    ys = np.array([p[1] for p in profile], dtype=float)
    return float(np.interp(target_ph, xs, ys))


def parse_mut_pos(mut_str: str) -> int | None:
    if mut_str == "WT":
        return None
    m = re.search(r"(\d+)", mut_str)
    return int(m.group(1)) if m else None


def extract_and_titrate(case: dict, workdir: Path, lig_param_dir: Path) -> dict:
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("holo", case["holo_cif"])
    model = next(struct.get_models())
    ch_a = model["A"]
    ch_b = model["B"]

    # Extract standard protein residues (1..N_prot) heavy atoms
    prot_res_list = [r for r in ch_a.get_residues() if r.id[0] == " "]
    n_prot = len(prot_res_list)

    # Write clean heavy-atom protein PDB for PROPKA3
    raw_prot_pdb = workdir / "prot_raw.pdb"
    raw_lines = []
    serial = 1
    cys_sg = {}
    res_names_by_idx = {}
    for idx, res in enumerate(prot_res_list, start=1):
        rname = res.resname.strip()
        res_names_by_idx[idx] = rname
        for atom in res.get_atoms():
            if atom.element == "H":
                continue
            aname = atom.get_name().strip()
            if aname == "OXT":
                continue
            if rname == "CYS" and aname == "SG":
                cys_sg[idx] = atom.get_coord().copy()
            x, y, z = atom.get_coord()
            elem = (atom.element or aname[0]).strip().rjust(2)
            an_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            raw_lines.append(f"ATOM  {serial:5d} {an_fmt} {rname:>3s} A{idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem}\n")
            serial += 1
    raw_lines.append("TER\nEND\n")
    raw_prot_pdb.write_text("".join(raw_lines), encoding="utf-8")

    # Detect disulfide bridges (SG-SG < 2.5 A)
    disulfides: list[tuple[int, int]] = []
    cys_ids = sorted(cys_sg.keys())
    paired_cys = set()
    for i_idx, r1 in enumerate(cys_ids):
        for r2 in cys_ids[i_idx + 1:]:
            if r1 in paired_cys or r2 in paired_cys:
                continue
            d = float(np.linalg.norm(cys_sg[r1] - cys_sg[r2]))
            if d < 2.5:
                disulfides.append((r1, r2))
                paired_cys.add(r1)
                paired_cys.add(r2)

    # Run PROPKA3
    pk_mol = pk_run.single(str(raw_prot_pdb), optargs=["--quiet"], write_pka=False)
    conf = pk_mol.conformations["AVR"]
    pka_map: dict[int, tuple[str, float]] = {}
    for g in conf.groups:
        if g.residue_type in ("ASP", "GLU", "HIS", "LYS", "ARG", "TYR", "CYS"):
            pka_map[int(g.atom.res_num)] = (str(g.residue_type), float(g.pka_value))
    prof = pk_mol.get_folding_profile()[0]
    ph = float(case["pH"])
    dg_opt_ph = interp_profile(prof, ph)
    dg_opt_7 = interp_profile(prof, 7.0)

    # Assign Amber ff19SB titrated residue names and compute net protein charge
    amber_resname = {}
    net_prot_charge = 0  # N-term (+1) and C-term (-1) cancel at pH 2-9.5 (or near 0)
    n_ash = n_glh = n_hip = n_lyn = 0
    for idx in range(1, n_prot + 1):
        rn = res_names_by_idx[idx]
        if idx in paired_cys:
            amber_resname[idx] = "CYX"
        elif rn == "ASP":
            pka = pka_map.get(idx, ("ASP", 3.8))[1]
            if pka > ph:
                amber_resname[idx] = "ASH"
                n_ash += 1
            else:
                amber_resname[idx] = "ASP"
                net_prot_charge -= 1
        elif rn == "GLU":
            pka = pka_map.get(idx, ("GLU", 4.5))[1]
            if pka > ph:
                amber_resname[idx] = "GLH"
                n_glh += 1
            else:
                amber_resname[idx] = "GLU"
                net_prot_charge -= 1
        elif rn == "HIS":
            pka = pka_map.get(idx, ("HIS", 6.5))[1]
            if pka > ph:
                amber_resname[idx] = "HIP"
                net_prot_charge += 1
                n_hip += 1
            else:
                amber_resname[idx] = "HIE"
        elif rn == "LYS":
            pka = pka_map.get(idx, ("LYS", 10.5))[1]
            if pka < ph:
                amber_resname[idx] = "LYN"
                n_lyn += 1
            else:
                amber_resname[idx] = "LYS"
                net_prot_charge += 1
        elif rn == "ARG":
            amber_resname[idx] = "ARG"
            net_prot_charge += 1
        else:
            amber_resname[idx] = rn

    # Verify ligand heavy-atom order 1-to-1 with LIG.sdf / LIG.mol2
    lig_heavy_names = load_mol2_heavy_names(lig_param_dir / "LIG.mol2")
    sdf_mol = Chem.SDMolSupplier(str(lig_param_dir / "LIG.sdf"), removeHs=True)[0]
    sdf_conf = sdf_mol.GetConformer()
    cif_lig_atoms = [a for r in ch_b.get_residues() for a in r.get_atoms() if a.element != "H"]
    assert len(cif_lig_atoms) == len(lig_heavy_names) == 34, f"Unexpected LIG heavy atom count: {len(cif_lig_atoms)}"
    max_bl_diff = 0.0
    for b in sdf_mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        d_sdf = float(np.linalg.norm(np.array(sdf_conf.GetAtomPosition(i)) - np.array(sdf_conf.GetAtomPosition(j))))
        d_cif = float(np.linalg.norm(cif_lig_atoms[i].get_coord() - cif_lig_atoms[j].get_coord()))
        max_bl_diff = max(max_bl_diff, abs(d_sdf - d_cif))
    assert max_bl_diff < 0.30, f"LIG bond-length topology mismatch: max_diff={max_bl_diff:.3f} A"

    # Center protein + ligand at origin (0,0,0)
    all_xyz = []
    for res in prot_res_list:
        for atom in res.get_atoms():
            if atom.element != "H" and atom.get_name().strip() != "OXT":
                all_xyz.append(atom.get_coord())
    for atom in cif_lig_atoms:
        all_xyz.append(atom.get_coord())
    all_xyz = np.array(all_xyz, dtype=float)
    com = all_xyz.mean(axis=0)
    centered_xyz = all_xyz - com
    lo = centered_xyz.min(axis=0)
    hi = centered_xyz.max(axis=0)

    # Write centered prot_lig.pdb with Amber residue names + exact LIG.mol2 atom names
    prot_lig_pdb = workdir / "prot_lig.pdb"
    pl_lines = []
    serial = 1
    n_prot_atoms = 0
    for idx, res in enumerate(prot_res_list, start=1):
        rn_amb = amber_resname[idx]
        for atom in res.get_atoms():
            if atom.element == "H":
                continue
            aname = atom.get_name().strip()
            if aname == "OXT":
                continue
            x, y, z = atom.get_coord() - com
            elem = (atom.element or aname[0]).strip().rjust(2)
            an_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            pl_lines.append(f"ATOM  {serial:5d} {an_fmt} {rn_amb:>3s} A{idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem}\n")
            serial += 1
            n_prot_atoms += 1
    pl_lines.append("TER\n")
    lig_resnum = n_prot + 1
    for i_a, (atom, m2_name) in enumerate(zip(cif_lig_atoms, lig_heavy_names)):
        x, y, z = atom.get_coord() - com
        elem = (atom.element or m2_name[0]).strip().rjust(2)
        an_fmt = f" {m2_name:<3s}" if len(m2_name) < 4 else f"{m2_name:<4s}"
        pl_lines.append(f"HETATM{serial:5d} {an_fmt} LIG B{lig_resnum:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem}\n")
        serial += 1
    pl_lines.append("TER\nEND\n")
    prot_lig_pdb.write_text("".join(pl_lines), encoding="utf-8")

    dyad = CATALYTIC_DYAD[case["uniprot_id"]]
    acid_id, base_id = dyad["acid"], dyad["base"]
    acid_rn = amber_resname[acid_id]
    base_rn = amber_resname[base_id]
    acid_pka = pka_map[acid_id][1] if acid_id in pka_map else float("nan")
    base_pka = pka_map[base_id][1] if base_id in pka_map else float("nan")
    mut_pos = parse_mut_pos(case["mature_mutation_str"])
    mut_pka = pka_map[mut_pos][1] if (mut_pos is not None and mut_pos in pka_map) else float("nan")
    catalytic_dyad_intact = bool(res_names_by_idx[acid_id] == "GLU" and res_names_by_idx[base_id] == "ASP")
    catalytic_prot_intact = bool(acid_rn == "GLH" and base_rn == "ASP")

    return {
        "n_prot": n_prot,
        "n_prot_atoms": n_prot_atoms,
        "lig_resnum": lig_resnum,
        "disulfides": disulfides,
        "lo": lo,
        "hi": hi,
        "prot_lig_pdb": prot_lig_pdb,
        "amber_resname": amber_resname,
        "res_names_by_idx": res_names_by_idx,
        "net_prot_charge": net_prot_charge,
        "n_ash": n_ash,
        "n_glh": n_glh,
        "n_hip": n_hip,
        "n_lyn": n_lyn,
        "acid_res_orig": res_names_by_idx[acid_id],
        "base_res_orig": res_names_by_idx[base_id],
        "acid_amber_state": acid_rn,
        "base_amber_state": base_rn,
        "acid_pka": round(acid_pka, 3) if np.isfinite(acid_pka) else float("nan"),
        "base_pka": round(base_pka, 3) if np.isfinite(base_pka) else float("nan"),
        "mut_site_pka": round(mut_pka, 3) if np.isfinite(mut_pka) else float("nan"),
        "catalytic_dyad_intact": catalytic_dyad_intact,
        "catalytic_prot_intact": catalytic_prot_intact,
        "propka_dg_opt_at_pH": round(dg_opt_ph, 4),
        "propka_dg_opt_at_7": round(dg_opt_7, 4),
        "propka_ddg_pH_penalty": round(dg_opt_ph - dg_opt_7, 4),
        "lig_max_bl_diff_A": round(max_bl_diff, 4),
    }


def build_amber_topology(case: dict, prep: dict, workdir: Path, lig_param_dir: Path, use_hmr: bool) -> dict:
    mid = case["matrix_id"]
    ph = float(case["pH"])
    lo, hi = prep["lo"], prep["hi"]
    # Estimate box volume with 11 A padding each side
    dims = (hi - lo) + 22.0
    vol_L = float(dims[0] * dims[1] * dims[2]) * 1e-27

    n_hla = 0
    n_lac = 0
    tleap_input_pdb = prep["prot_lig_pdb"]
    solvate_pad = 11.0
    salt_conc_M = 0.15

    if mid == "M1_AcidJuice":
        salt_conc_M = 0.05
        solvate_pad = 9.5
        # 100 mM total L-lactic acid / L-lactate (pKa = 3.86)
        n_tot = max(12, min(40, int(round(0.100 * 6.02214e23 * vol_L))))
        frac_lac = 1.0 / (1.0 + 10.0 ** (3.86 - ph))
        n_lac = int(round(n_tot * frac_lac))
        n_hla = n_tot - n_lac
        # Guarantee at least 1 of each when pH is in [2.0, 5.0] so both species are physically sampled when nonzero
        if n_lac == 0 and ph >= 2.0:
            n_lac = 1
            n_hla = max(1, n_tot - 1)
        if n_hla == 0 and ph <= 5.0:
            n_hla = 1
            n_lac = max(1, n_tot - 1)

        blo = lo - 8.5
        bhi = hi + 8.5
        pm_lines = [
            "tolerance 2.2",
            "filetype pdb",
            "output packed_raw.pdb",
            "seed 20261218",
            "nloop 200",
            f"structure {prep['prot_lig_pdb'].name}",
            "  number 1",
            "  fixed 0. 0. 0. 0. 0. 0.",
            "end structure",
        ]
        if n_hla > 0:
            shutil.copy2(lig_param_dir / "HLA.pdb", workdir / "HLA.pdb")
            pm_lines += [
                "structure HLA.pdb",
                f"  number {n_hla}",
                f"  inside box {blo[0]:.2f} {blo[1]:.2f} {blo[2]:.2f} {bhi[0]:.2f} {bhi[1]:.2f} {bhi[2]:.2f}",
                "end structure",
            ]
        if n_lac > 0:
            shutil.copy2(lig_param_dir / "LAC.pdb", workdir / "LAC.pdb")
            pm_lines += [
                "structure LAC.pdb",
                f"  number {n_lac}",
                f"  inside box {blo[0]:.2f} {blo[1]:.2f} {blo[2]:.2f} {bhi[0]:.2f} {bhi[1]:.2f} {bhi[2]:.2f}",
                "end structure",
            ]
        pm_in = "\n".join(pm_lines) + "\n"
        (workdir / "packmol.inp").write_text(pm_in, encoding="utf-8")
        run_cmd(f"{PACKMOL_BIN} < packmol.inp", cwd=workdir, shell=True, log_path=workdir / "packmol.log")

        # Reformat packed_raw.pdb with clean TER cards between protein, LIG, and every HLA/LAC molecule
        hla_nat = count_pdb_atoms(workdir / "HLA.pdb") if n_hla > 0 else 0
        lac_nat = count_pdb_atoms(workdir / "LAC.pdb") if n_lac > 0 else 0
        atom_lines = [ln for ln in (workdir / "packed_raw.pdb").read_text(encoding="utf-8").splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
        expected = prep["n_prot_atoms"] + 34 + n_hla * hla_nat + n_lac * lac_nat
        assert len(atom_lines) == expected, f"packmol atom mismatch: {len(atom_lines)} vs {expected}"

        out_lines = []
        pos = 0
        for ln in atom_lines[pos:pos + prep["n_prot_atoms"]]:
            out_lines.append(ln + "\n")
        out_lines.append("TER\n")
        pos += prep["n_prot_atoms"]
        for ln in atom_lines[pos:pos + 34]:
            out_lines.append(ln + "\n")
        out_lines.append("TER\n")
        pos += 34
        cur_res = prep["lig_resnum"] + 1
        for _ in range(n_hla):
            for ln in atom_lines[pos:pos + hla_nat]:
                out_lines.append(f"{ln[:17]}HLA C{cur_res:4d}{ln[26:]}\n")
            out_lines.append("TER\n")
            pos += hla_nat
            cur_res += 1
        for _ in range(n_lac):
            for ln in atom_lines[pos:pos + lac_nat]:
                out_lines.append(f"{ln[:17]}LAC D{cur_res:4d}{ln[26:]}\n")
            out_lines.append("TER\n")
            pos += lac_nat
            cur_res += 1
        out_lines.append("END\n")
        tleap_input_pdb = workdir / "packed_for_tleap.pdb"
        tleap_input_pdb.write_text("".join(out_lines), encoding="utf-8")

    # Estimate extra NaCl pairs for target ionic strength (50 mM for M1, 150 mM for M0/M4)
    n_salt = max(4, int(round(salt_conc_M * 6.02214e23 * vol_L)))

    tleap_lines = [
        "source leaprc.protein.ff19SB",
        "source leaprc.water.opc",
        "source leaprc.gaff2",
        "set default PBradii mbondi3",
        f"LIG = loadmol2 {lig_param_dir / 'LIG.mol2'}",
        f"loadamberparams {lig_param_dir / 'LIG.frcmod'}",
        f"HLA = loadmol2 {lig_param_dir / 'HLA.mol2'}",
        f"loadamberparams {lig_param_dir / 'HLA.frcmod'}",
        f"LAC = loadmol2 {lig_param_dir / 'LAC.mol2'}",
        f"loadamberparams {lig_param_dir / 'LAC.frcmod'}",
        f"sys = loadpdb {tleap_input_pdb.name}",
    ]
    for r1, r2 in prep["disulfides"]:
        tleap_lines.append(f"bond sys.{r1}.SG sys.{r2}.SG")
    tleap_lines += [
        f"solvatebox sys OPCBOX {solvate_pad:.1f}",
        "addionsrand sys Na+ 0",
        "addionsrand sys Cl- 0",
        f"addionsrand sys Na+ {n_salt} Cl- {n_salt}",
        "check sys",
        "saveamberparm sys sys_raw.prmtop sys.inpcrd",
        "quit",
    ]
    (workdir / "tleap.in").write_text("\n".join(tleap_lines) + "\n", encoding="utf-8")
    res = run_cmd(["tleap", "-f", "tleap.in"], cwd=workdir, log_path=workdir / "tleap_run.log")
    if "FATAL:" in res.stdout or not (workdir / "sys_raw.prmtop").is_file() or (workdir / "sys_raw.prmtop").stat().st_size == 0:
        raise RuntimeError(f"tleap failed for {case['case_id']}:\n{res.stdout[-1500:]}")

    prmtop_md = workdir / "sys_raw.prmtop"
    if use_hmr:
        pm_script = "HMassRepartition\noutparm sys_hmr.prmtop\nquit\n"
        (workdir / "hmr.in").write_text(pm_script, encoding="utf-8")
        run_cmd(["parmed", "-O", "-p", "sys_raw.prmtop", "-i", "hmr.in"], cwd=workdir, log_path=workdir / "parmed.log")
        assert (workdir / "sys_hmr.prmtop").is_file() and (workdir / "sys_hmr.prmtop").stat().st_size > 0
        prmtop_md = workdir / "sys_hmr.prmtop"

    # Count total atoms and waters from sys_raw.prmtop using quick header read
    u_check = mda.Universe(str(workdir / "sys_raw.prmtop"), str(workdir / "sys.inpcrd"))
    n_atoms_tot = int(u_check.atoms.n_atoms)
    n_wat = int(u_check.select_atoms("resname WAT").n_residues)

    return {
        "prmtop_raw": workdir / "sys_raw.prmtop",
        "prmtop_md": prmtop_md,
        "inpcrd": workdir / "sys.inpcrd",
        "n_hla": n_hla,
        "n_lac": n_lac,
        "n_salt_pairs": n_salt,
        "salt_conc_M": salt_conc_M,
        "n_atoms_total": n_atoms_tot,
        "n_waters": n_wat,
    }


def run_amber_md(case: dict, prep: dict, topo: dict, workdir: Path, prod_ns: float, use_hmr: bool) -> dict:
    n_prot = prep["n_prot"]
    lig_res = prep["lig_resnum"]
    temp_k = float(case["temp_K"])
    restraint_mask = f":1-{n_prot}@CA,C,N,O | :{lig_res}&!@H="

    (workdir / "min1.in").write_text(
        f"Restrained minimization\n"
        f"&cntrl\n"
        f"  imin=1, maxcyc=1500, ncyc=500,\n"
        f"  ntb=1, cut=9.0, ntr=1, restraint_wt=10.0,\n"
        f"  restraintmask='{restraint_mask}',\n"
        f"  ntpr=250,\n"
        f"/\n",
        encoding="utf-8",
    )
    (workdir / "min2.in").write_text(
        "Unrestrained minimization\n"
        "&cntrl\n"
        "  imin=1, maxcyc=1500, ncyc=500,\n"
        "  ntb=1, cut=9.0, ntpr=250,\n"
        "/\n",
        encoding="utf-8",
    )
    # 50 ps NVT heating (dt=0.002 -> 25000 steps)
    heat_steps = 25000 if prod_ns >= 0.5 else 5000
    (workdir / "heat.in").write_text(
        f"NVT heating to {temp_k:.2f} K\n"
        f"&cntrl\n"
        f"  imin=0, irest=0, ntx=1,\n"
        f"  nstlim={heat_steps}, dt=0.002,\n"
        f"  ntc=2, ntf=2, cut=9.0, ntb=1,\n"
        f"  ntt=3, gamma_ln=2.0, ig=-1,\n"
        f"  tempi=50.0, temp0={temp_k:.2f},\n"
        f"  ntr=1, restraint_wt=2.0, restraintmask='{restraint_mask}',\n"
        f"  ntpr=2500, ntwr=5000, ntwx=0, iwrap=1,\n"
        f"  nmropt=1,\n"
        f"/\n"
        f"&wt type='TEMP0', istep1=0, istep2={heat_steps}, value1=50.0, value2={temp_k:.2f} /\n"
        f"&wt type='END' /\n",
        encoding="utf-8",
    )
    # 3-stage NPT density & relaxation equilibration (prevents pmemd.cuda box-shrink grid error!)
    (workdir / "equil0.in").write_text(
        f"NPT density pre-equil 1 at {temp_k:.2f} K\n"
        f"&cntrl\n"
        f"  imin=0, irest=1, ntx=5,\n"
        f"  nstlim=5000, dt=0.002,\n"
        f"  ntc=2, ntf=2, cut=9.0, ntb=2,\n"
        f"  ntp=1, pres0=1.0, barostat=1, taup=2.0,\n"
        f"  ntt=3, gamma_ln=2.0, ig=-1, temp0={temp_k:.2f},\n"
        f"  ntr=1, restraint_wt=2.0, restraintmask='{restraint_mask}',\n"
        f"  ntpr=2500, ntwr=5000, ntwx=0, iwrap=1,\n"
        f"/\n",
        encoding="utf-8",
    )
    (workdir / "equil1.in").write_text(
        f"NPT density pre-equil 2 at {temp_k:.2f} K\n"
        f"&cntrl\n"
        f"  imin=0, irest=1, ntx=5,\n"
        f"  nstlim=10000, dt=0.002,\n"
        f"  ntc=2, ntf=2, cut=9.0, ntb=2,\n"
        f"  ntp=1, pres0=1.0, barostat=1, taup=2.0,\n"
        f"  ntt=3, gamma_ln=2.0, ig=-1, temp0={temp_k:.2f},\n"
        f"  ntr=1, restraint_wt=0.5, restraintmask='{restraint_mask}',\n"
        f"  ntpr=5000, ntwr=10000, ntwx=0, iwrap=1,\n"
        f"/\n",
        encoding="utf-8",
    )
    equil_steps = 85000 if prod_ns >= 0.5 else 10000
    (workdir / "equil.in").write_text(
        f"NPT equilibration at {temp_k:.2f} K\n"
        f"&cntrl\n"
        f"  imin=0, irest=1, ntx=5,\n"
        f"  nstlim={equil_steps}, dt=0.002,\n"
        f"  ntc=2, ntf=2, cut=9.0, ntb=2,\n"
        f"  ntp=1, pres0=1.0, barostat=2, mcbarint=100,\n"
        f"  ntt=3, gamma_ln=2.0, ig=-1, temp0={temp_k:.2f},\n"
        f"  ntpr=5000, ntwr=10000, ntwx=0, iwrap=1,\n"
        f"/\n",
        encoding="utf-8",
    )
    # Production NPT (dt=0.004 with HMR, or dt=0.002 without HMR), saving ~250 frames (every 20 ps for 5 ns)
    dt_prod = 0.004 if use_hmr else 0.002
    prod_steps = int(round((prod_ns * 1000.0) / dt_prod))
    n_target_frames = 250 if prod_ns >= 1.0 else max(20, int(round(prod_ns * 200)))
    ntwx = max(500, prod_steps // n_target_frames)
    (workdir / "prod.in").write_text(
        f"NPT production {prod_ns:.2f} ns at {temp_k:.2f} K\n"
        f"&cntrl\n"
        f"  imin=0, irest=1, ntx=5,\n"
        f"  nstlim={prod_steps}, dt={dt_prod:.4f},\n"
        f"  ntc=2, ntf=2, cut=9.0, ntb=2,\n"
        f"  ntp=1, pres0=1.0, barostat=2, mcbarint=100,\n"
        f"  ntt=3, gamma_ln=2.0, ig=-1, temp0={temp_k:.2f},\n"
        f"  ntpr={ntwx}, ntwr={ntwx*5}, ntwx={ntwx}, iwrap=1, ioutfm=1,\n"
        f"/\n",
        encoding="utf-8",
    )

    p_md = topo["prmtop_md"].name
    t0 = time.time()
    run_cmd(["pmemd.cuda_SPFP", "-O", "-i", "min1.in", "-o", "min1.out", "-p", p_md, "-c", "sys.inpcrd", "-r", "min1.rst7", "-ref", "sys.inpcrd"], cwd=workdir)
    run_cmd(["pmemd.cuda_SPFP", "-O", "-i", "min2.in", "-o", "min2.out", "-p", p_md, "-c", "min1.rst7", "-r", "min2.rst7"], cwd=workdir)
    run_cmd(["pmemd.cuda_SPFP", "-O", "-i", "heat.in", "-o", "heat.out", "-p", p_md, "-c", "min2.rst7", "-r", "heat.rst7", "-ref", "min2.rst7"], cwd=workdir)
    run_cmd(["pmemd.cuda_SPFP", "-O", "-i", "equil0.in", "-o", "equil0.out", "-p", p_md, "-c", "heat.rst7", "-r", "equil0.rst7", "-ref", "heat.rst7"], cwd=workdir)
    run_cmd(["pmemd.cuda_SPFP", "-O", "-i", "equil1.in", "-o", "equil1.out", "-p", p_md, "-c", "equil0.rst7", "-r", "equil1.rst7", "-ref", "equil0.rst7"], cwd=workdir)
    run_cmd(["pmemd.cuda_SPFP", "-O", "-i", "equil.in", "-o", "equil.out", "-p", p_md, "-c", "equil1.rst7", "-r", "equil.rst7"], cwd=workdir)
    t_prod0 = time.time()
    run_cmd(["pmemd.cuda_SPFP", "-O", "-i", "prod.in", "-o", "prod.out", "-p", p_md, "-c", "equil.rst7", "-r", "prod.rst7", "-x", "prod.nc"], cwd=workdir)
    t_end = time.time()

    return {
        "md_total_sec": round(t_end - t0, 2),
        "md_prod_sec": round(t_end - t_prod0, 2),
        "prod_ns": prod_ns,
        "dt_prod_ps": dt_prod,
    }


def parse_sander_imin5_energies(out_path: Path) -> pd.DataFrame:
    rows = []
    txt = out_path.read_text(encoding="utf-8", errors="ignore")
    # Match each minimization/frame energy block
    blocks = txt.split("FINAL RESULTS")
    for blk in blocks[1:]:
        m_en = re.search(r"^\s*1\s+([-\d.Ee+]+)", blk, flags=re.M)
        m_vdw = re.search(r"VDWAALS\s*=\s*([-\d.Ee+]+)", blk)
        m_eel = re.search(r"EEL\s*=\s*([-\d.Ee+]+)", blk)
        m_egb = re.search(r"EGB\s*=\s*([-\d.Ee+]+)", blk)
        m_esurf = re.search(r"ESURF\s*=\s*([-\d.Ee+]+)", blk)
        if m_en and m_vdw and m_eel and m_egb:
            rows.append({
                "total": float(m_en.group(1)),
                "vdw": float(m_vdw.group(1)),
                "eel": float(m_eel.group(1)),
                "egb": float(m_egb.group(1)),
                "esurf": float(m_esurf.group(1)) if m_esurf else 0.0,
            })
    return pd.DataFrame(rows)


def analyze_and_archive(case: dict, prep: dict, topo: dict, workdir: Path, paths) -> dict:
    n_prot = prep["n_prot"]
    lig_res = prep["lig_resnum"]
    dyad = CATALYTIC_DYAD[case["uniprot_id"]]
    acid_id, base_id = dyad["acid"], dyad["base"]
    case_id = case["case_id"]

    # 1. cpptraj: autoimage, RMSD, RMSF, Hbonds, compact stripped shell trajectory
    cpptraj_1 = (
        f"parm sys_raw.prmtop\n"
        f"trajin prod.nc\n"
        f"reference min2.rst7\n"
        f"autoimage anchor :1-{n_prot}\n"
        f"rms rms_ca :1-{n_prot}@CA reference out rms_ca.dat\n"
        f"atomicfluct rmsf_ca :1-{n_prot}@CA byres out rmsf_ca.dat\n"
        f"rms rms_lig :{lig_res}&!@H= nofit reference out rms_lig.dat\n"
        f"hbond hb_prot :1-{n_prot} out hb_prot.dat\n"
        f"hbond hb_p2l donormask :1-{n_prot} acceptormask :{lig_res} out hb_p2l.dat\n"
        f"hbond hb_l2p donormask :{lig_res} acceptormask :1-{n_prot} out hb_l2p.dat\n"
        f"trajout prod_imaged.nc netcdf\n"
        f"run\n"
        f"clear trajin\n"
        f"trajin prod_imaged.nc\n"
        f"strip :Na+,Cl-\n"
        f"closest 150 :1-{lig_res} parmout stripped_shell.prmtop\n"
        f"trajout stripped_shell.nc netcdf\n"
        f"run\n"
        f"quit\n"
    )
    (workdir / "cpptraj_main.in").write_text(cpptraj_1, encoding="utf-8")
    run_cmd(["cpptraj", "-i", "cpptraj_main.in"], cwd=workdir, log_path=workdir / "cpptraj_main.log")

    # 2. Load imaged full-box trajectory with MDAnalysis for NAC, lactate intrusion, catalytic-loop RMSF, and 3 QM snapshots
    u = mda.Universe(str(workdir / "sys_raw.prmtop"), str(workdir / "prod_imaged.nc"))
    n_frames = len(u.trajectory)
    assert n_frames >= 10, f"Too few production frames: {n_frames}"

    # Determine catalytic donor/base atoms dynamically (handles E35A / E35H gracefully!)
    acid_orig = prep["acid_res_orig"]
    if acid_orig in ("GLU", "ASP"):
        acid_sel = u.select_atoms(f"resid {acid_id} and name OE1 OE2 OD1 OD2")
    elif acid_orig == "HIS":
        acid_sel = u.select_atoms(f"resid {acid_id} and name ND1 NE2")
    else:
        acid_sel = u.select_atoms(f"resid {acid_id} and name CB CA")
    base_sel = u.select_atoms(f"resid {base_id} and name OD1 OD2 OE1 OE2")
    if len(base_sel) == 0:
        base_sel = u.select_atoms(f"resid {base_id} and name CB CA")

    lig_o_sel = u.select_atoms(f"resid {lig_res} and name {LIG_GLYCOSIDIC_O}")
    lig_c_sel = u.select_atoms(f"resid {lig_res} and name {LIG_ANOMERIC_C}")
    lig_all_o = u.select_atoms(f"resid {lig_res} and name O*")
    lig_all_c = u.select_atoms(f"resid {lig_res} and name C*")
    dyad_heavy = u.select_atoms(f"(resid {acid_id} or resid {base_id}) and not name H*")
    cosol_heavy = u.select_atoms("(resname HLA or resname LAC) and not name H*")

    # Identify catalytic loop residues (within 8.0 A of catalytic dyad in frame 0)
    u.trajectory[0]
    cat_loop_resids = sorted(set(u.select_atoms(f"(resid 1:{n_prot}) and around 8.0 (resid {acid_id} or resid {base_id})").resids.tolist()) | {acid_id, base_id})

    d_acid_arr = np.zeros(n_frames, dtype=float)
    d_base_arr = np.zeros(n_frames, dtype=float)
    d_acid_any_arr = np.zeros(n_frames, dtype=float)
    d_base_any_arr = np.zeros(n_frames, dtype=float)
    d_dyad_arr = np.zeros(n_frames, dtype=float)
    lac_intrude = np.zeros(n_frames, dtype=bool)
    lac_min_d = np.full(n_frames, np.nan, dtype=float)

    for fi, _ in enumerate(u.trajectory):
        da = np.linalg.norm(acid_sel.positions[:, None, :] - lig_o_sel.positions[None, :, :], axis=-1).min()
        db = np.linalg.norm(base_sel.positions[:, None, :] - lig_c_sel.positions[None, :, :], axis=-1).min()
        da_any = np.linalg.norm(acid_sel.positions[:, None, :] - lig_all_o.positions[None, :, :], axis=-1).min()
        db_any = np.linalg.norm(base_sel.positions[:, None, :] - lig_all_c.positions[None, :, :], axis=-1).min()
        dd = np.linalg.norm(acid_sel.positions[:, None, :] - base_sel.positions[None, :, :], axis=-1).min()
        d_acid_arr[fi] = float(da)
        d_base_arr[fi] = float(db)
        d_acid_any_arr[fi] = float(da_any)
        d_base_any_arr[fi] = float(db_any)
        d_dyad_arr[fi] = float(dd)
        if len(cosol_heavy) > 0:
            dc = float(np.linalg.norm(cosol_heavy.positions[:, None, :] - dyad_heavy.positions[None, :, :], axis=-1).min())
            lac_min_d[fi] = dc
            lac_intrude[fi] = dc <= 4.5

    # Compute averages over equilibrated window (last 70% of production)
    eq_start = max(1, int(round(0.30 * n_frames)))
    rms_ca = np.loadtxt(workdir / "rms_ca.dat", comments="#")[:, 1]
    rms_lig = np.loadtxt(workdir / "rms_lig.dat", comments="#")[:, 1]
    rmsf_df = np.loadtxt(workdir / "rmsf_ca.dat", comments="#")
    rmsf_map = {int(round(r[0])): float(r[1]) for r in rmsf_df}
    hb_prot = np.loadtxt(workdir / "hb_prot.dat", comments="#")[:, 1]
    hb_p2l = np.loadtxt(workdir / "hb_p2l.dat", comments="#")[:, 1]
    hb_l2p = np.loadtxt(workdir / "hb_l2p.dat", comments="#")[:, 1]

    cat_loop_rmsf = float(np.mean([rmsf_map[r] for r in cat_loop_resids if r in rmsf_map]))
    mut_pos = parse_mut_pos(case["mature_mutation_str"])
    mut_site_rmsf = float(rmsf_map[mut_pos]) if (mut_pos is not None and mut_pos in rmsf_map) else float("nan")

    d_acid_eq = d_acid_arr[eq_start:]
    d_base_eq = d_base_arr[eq_start:]
    d_acid_any_eq = d_acid_any_arr[eq_start:]
    d_base_any_eq = d_base_any_arr[eq_start:]
    nac_frac_45 = float(np.mean((d_acid_any_eq <= 4.5) & (d_base_any_eq <= 5.0))) if prep["catalytic_dyad_intact"] else 0.0
    nac_frac_55 = float(np.mean((d_acid_any_eq <= 5.5) & (d_base_any_eq <= 5.5))) if prep["catalytic_dyad_intact"] else 0.0
    nac_scissile_65 = float(np.mean((d_acid_eq <= 6.5) & (d_base_eq <= 6.5))) if prep["catalytic_dyad_intact"] else 0.0
    lac_rate = float(np.mean(lac_intrude[eq_start:])) if len(cosol_heavy) > 0 else 0.0
    lac_min_mean = float(np.nanmean(lac_min_d[eq_start:])) if len(cosol_heavy) > 0 else float("nan")

    # 3. Export 3 well-spaced equilibrated full-solvent QM snapshots (protein + LIG + cosolutes/waters within 10 A of dyad+LIG)
    snap_dir = paths.xtb_dir / "pilot_snapshots" / case_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    # Divide [eq_start, n_frames) into 3 windows and pick the best NAC frame in each window
    win_edges = np.linspace(eq_start, n_frames, 4, dtype=int)
    chosen_frames = []
    for wi in range(3):
        lo_f, hi_f = int(win_edges[wi]), max(int(win_edges[wi]) + 1, int(win_edges[wi + 1]))
        scores = d_acid_arr[lo_f:hi_f] + d_base_arr[lo_f:hi_f]
        best_f = lo_f + int(np.argmin(scores))
        chosen_frames.append(best_f)
        u.trajectory[best_f]
        sel_qm_env = u.select_atoms(
            f"(resid 1:{lig_res}) or (byres ((resname WAT HLA LAC) and around 10.0 (resid {acid_id} or resid {base_id} or resid {lig_res})))"
        )
        sel_qm_env.write(str(snap_dir / f"snap_{wi+1}.pdb"))

    # 4. Single-trajectory MM-GBSA (igb=8 GBneck2 + gbsa=1) over 25 frames spanning [eq_start, n_frames)
    gbsa_stride = max(1, (n_frames - eq_start) // 25)
    gbsa_start_1idx = eq_start + 1
    cpptraj_gbsa = (
        f"parm sys_raw.prmtop\n"
        f"trajin prod_imaged.nc {gbsa_start_1idx} {n_frames} {gbsa_stride}\n"
        f"strip !(:1-{lig_res}) parmout complex_dry.prmtop\n"
        f"trajout complex_dry.nc netcdf\n"
        f"run\n"
        f"clear all\n"
        f"parm sys_raw.prmtop\n"
        f"trajin prod_imaged.nc {gbsa_start_1idx} {n_frames} {gbsa_stride}\n"
        f"strip !(:1-{n_prot}) parmout receptor_dry.prmtop\n"
        f"trajout receptor_dry.nc netcdf\n"
        f"run\n"
        f"clear all\n"
        f"parm sys_raw.prmtop\n"
        f"trajin prod_imaged.nc {gbsa_start_1idx} {n_frames} {gbsa_stride}\n"
        f"strip !(:{lig_res}) parmout ligand_dry.prmtop\n"
        f"trajout ligand_dry.nc netcdf\n"
        f"run\n"
        f"quit\n"
    )
    (workdir / "cpptraj_gbsa.in").write_text(cpptraj_gbsa, encoding="utf-8")
    run_cmd(["cpptraj", "-i", "cpptraj_gbsa.in"], cwd=workdir, log_path=workdir / "cpptraj_gbsa.log")

    # Write dry first-frame rst7 coordinates for sander -c requirement
    cpptraj_rst = (
        "parm complex_dry.prmtop\ntrajin complex_dry.nc 1 1\ntrajout complex_dry.rst7 restart\nrun\nclear all\n"
        "parm receptor_dry.prmtop\ntrajin receptor_dry.nc 1 1\ntrajout receptor_dry.rst7 restart\nrun\nclear all\n"
        "parm ligand_dry.prmtop\ntrajin ligand_dry.nc 1 1\ntrajout ligand_dry.rst7 restart\nrun\nquit\n"
    )
    (workdir / "cpptraj_rst.in").write_text(cpptraj_rst, encoding="utf-8")
    run_cmd(["cpptraj", "-i", "cpptraj_rst.in"], cwd=workdir)

    saltcon = float(topo["salt_conc_M"])
    (workdir / "gbsa.in").write_text(
        f"Single-trajectory MM-GBSA igb=8\n"
        f"&cntrl\n"
        f"  imin=5, maxcyc=1, ntb=0, cut=999.0,\n"
        f"  igb=8, gbsa=1, saltcon={saltcon:.3f}, surften=0.0072,\n"
        f"/\n",
        encoding="utf-8",
    )
    for tag in ("complex", "receptor", "ligand"):
        run_cmd(
            ["sander", "-O", "-i", "gbsa.in", "-o", f"gbsa_{tag}.out", "-p", f"{tag}_dry.prmtop", "-c", f"{tag}_dry.rst7", "-y", f"{tag}_dry.nc"],
            cwd=workdir,
            log_path=workdir / f"sander_{tag}.log",
        )
    df_c = parse_sander_imin5_energies(workdir / "gbsa_complex.out")
    df_r = parse_sander_imin5_energies(workdir / "gbsa_receptor.out")
    df_l = parse_sander_imin5_energies(workdir / "gbsa_ligand.out")
    n_gbsa = min(len(df_c), len(df_r), len(df_l))
    assert n_gbsa >= 5, f"GBSA parsed too few frames: {len(df_c)}, {len(df_r)}, {len(df_l)}"
    dg_bind = df_c["total"].values[:n_gbsa] - df_r["total"].values[:n_gbsa] - df_l["total"].values[:n_gbsa]
    dvdw_bind = df_c["vdw"].values[:n_gbsa] - df_r["vdw"].values[:n_gbsa] - df_l["vdw"].values[:n_gbsa]
    deel_bind = (df_c["eel"].values[:n_gbsa] + df_c["egb"].values[:n_gbsa]) - (df_r["eel"].values[:n_gbsa] + df_r["egb"].values[:n_gbsa]) - (df_l["eel"].values[:n_gbsa] + df_l["egb"].values[:n_gbsa])
    rec_e = df_r["total"].values[:n_gbsa]

    # 5. Copy compact stripped shell trajectory & topology to /public archive
    arch_dir = paths.md_dir / "pilot" / case_id
    arch_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(workdir / "stripped_shell.nc", arch_dir / "stripped_shell.nc")
    shutil.copy2(workdir / "stripped_shell.prmtop", arch_dir / "stripped_shell.prmtop")
    shell_mb = round((arch_dir / "stripped_shell.nc").stat().st_size / (1024 * 1024), 2)

    return {
        "n_prod_frames": n_frames,
        "core_backbone_rmsd_A": round(float(np.mean(rms_ca[eq_start:])), 4),
        "core_backbone_rmsd_sd_A": round(float(np.std(rms_ca[eq_start:])), 4),
        "core_rmsd_final_A": round(float(np.mean(rms_ca[-max(10, n_frames // 5):])), 4),
        "catalytic_loop_rmsf_A": round(cat_loop_rmsf, 4),
        "mut_site_rmsf_A": round(mut_site_rmsf, 4) if np.isfinite(mut_site_rmsf) else float("nan"),
        "ligand_rmsd_A": round(float(np.mean(rms_lig[eq_start:])), 4),
        "d_acid_O_mean_A": round(float(np.mean(d_acid_any_eq)), 4),
        "d_acid_O_min_A": round(float(np.min(d_acid_any_eq)), 4),
        "d_base_C_mean_A": round(float(np.mean(d_base_any_eq)), 4),
        "d_base_C_min_A": round(float(np.min(d_base_any_eq)), 4),
        "d_acid_scissile_O_mean_A": round(float(np.mean(d_acid_eq)), 4),
        "d_base_anomeric_C_mean_A": round(float(np.mean(d_base_eq)), 4),
        "d_dyad_OO_mean_A": round(float(np.mean(d_dyad_arr[eq_start:])), 4),
        "nac_frac_45": round(nac_frac_45, 4),
        "nac_frac_55": round(nac_frac_55, 4),
        "nac_scissile_65": round(nac_scissile_65, 4),
        "lactate_intrusion_rate": round(lac_rate, 4),
        "lactate_min_dist_mean_A": round(lac_min_mean, 4) if np.isfinite(lac_min_mean) else float("nan"),
        "hbonds_prot_mean": round(float(np.mean(hb_prot[eq_start:])), 3),
        "hbonds_prot_lig_mean": round(float(np.mean(hb_p2l[eq_start:] + hb_l2p[eq_start:])), 3),
        "gbsa_n_frames": n_gbsa,
        "gbsa_dG_bind_kcal": round(float(np.mean(dg_bind)), 3),
        "gbsa_dG_bind_sd_kcal": round(float(np.std(dg_bind)), 3),
        "gbsa_vdw_bind_kcal": round(float(np.mean(dvdw_bind)), 3),
        "gbsa_polar_bind_kcal": round(float(np.mean(deel_bind)), 3),
        "gbsa_receptor_E_kcal": round(float(np.mean(rec_e)), 3),
        "gbsa_receptor_E_sd_kcal": round(float(np.std(rec_e)), 3),
        "qm_snapshot_frames": chosen_frames,
        "qm_snapshot_dir": str(snap_dir),
        "stripped_traj_mb": shell_mb,
    }


def run_one_case(case: dict, paths, scratch_root: Path, prod_ns: float, use_hmr: bool) -> dict:
    case_id = case["case_id"]
    workdir = scratch_root / case_id
    if workdir.exists():
        shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    lig_param_dir = paths.md_dir / "ligand_params"
    t0 = time.time()
    try:
        prep = extract_and_titrate(case, workdir, lig_param_dir)
        topo = build_amber_topology(case, prep, workdir, lig_param_dir, use_hmr=use_hmr)
        md_info = run_amber_md(case, prep, topo, workdir, prod_ns=prod_ns, use_hmr=use_hmr)
        ana = analyze_and_archive(case, prep, topo, workdir, paths)
        result = {
            "status": "OK",
            "case_id": case_id,
            "record_id": case["record_id"],
            "uniprot_id": case["uniprot_id"],
            "mature_mutation_str": case["mature_mutation_str"],
            "matrix_id": case["matrix_id"],
            "pH": case["pH"],
            "temp_K": case["temp_K"],
            "is_wt": case["is_wt"],
            "n_disulfides": len(prep["disulfides"]),
            "disulfide_pairs": str(prep["disulfides"]),
            "net_prot_charge": prep["net_prot_charge"],
            "n_ash": prep["n_ash"],
            "n_glh": prep["n_glh"],
            "n_hip": prep["n_hip"],
            "n_lyn": prep["n_lyn"],
            "acid_res_orig": prep["acid_res_orig"],
            "base_res_orig": prep["base_res_orig"],
            "acid_amber_state": prep["acid_amber_state"],
            "base_amber_state": prep["base_amber_state"],
            "acid_pka": prep["acid_pka"],
            "base_pka": prep["base_pka"],
            "mut_site_pka": prep["mut_site_pka"],
            "catalytic_dyad_intact": prep["catalytic_dyad_intact"],
            "catalytic_prot_intact": prep["catalytic_prot_intact"],
            "propka_dg_opt_at_pH": prep["propka_dg_opt_at_pH"],
            "propka_dg_opt_at_7": prep["propka_dg_opt_at_7"],
            "propka_ddg_pH_penalty": prep["propka_ddg_pH_penalty"],
            "n_hla": topo["n_hla"],
            "n_lac": topo["n_lac"],
            "n_salt_pairs": topo["n_salt_pairs"],
            "n_atoms_total": topo["n_atoms_total"],
            "n_waters": topo["n_waters"],
            **md_info,
            **ana,
            "wall_sec": round(time.time() - t0, 2),
        }
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def merge_results(paths) -> None:
    case_dir = paths.results_dir / "pilot_gate3/md_cases"
    files = sorted(case_dir.glob("*.json"))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not rows:
        print("[04c-merge] No MD case JSONs found yet.")
        return
    df = pd.DataFrame(rows)
    # Compute delta vs matched (uniprot_id, matrix_id) WT baseline
    wt_df = df[df["is_wt"] == True].set_index(["uniprot_id", "matrix_id"])
    for col, sign_name in [
        ("core_backbone_rmsd_A", "delta_rmsd_vs_wt"),
        ("catalytic_loop_rmsf_A", "delta_cat_rmsf_vs_wt"),
        ("gbsa_dG_bind_kcal", "delta_gbsa_bind_vs_wt"),
        ("gbsa_receptor_E_kcal", "delta_gbsa_rec_vs_wt"),
        ("propka_dg_opt_at_pH", "delta_propka_dg_vs_wt"),
        ("hbonds_prot_mean", "delta_hbonds_vs_wt"),
        ("nac_frac_55", "delta_nac55_vs_wt"),
    ]:
        vals = []
        for _, r in df.iterrows():
            key = (r["uniprot_id"], r["matrix_id"])
            if key in wt_df.index and pd.notna(r[col]) and pd.notna(wt_df.loc[key, col]):
                vals.append(round(float(r[col]) - float(wt_df.loc[key, col]), 4))
            else:
                vals.append(float("nan"))
        df[sign_name] = vals

    out_p = paths.results_dir / "pilot_gate3/pilot_f5_md_metrics.parquet"
    df.to_parquet(out_p, index=False)
    df.to_csv(paths.results_dir / "pilot_gate3/pilot_f5_md_metrics.tsv", sep="\t", index=False)
    ok_n = int((df["status"] == "OK").sum())
    print(f"[04c-merge] Merged {len(df)} cases ({ok_n} OK) -> {out_p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice-start", type=int, default=0)
    ap.add_argument("--slice-end", type=int, default=35)
    ap.add_argument("--case-ids", nargs="*", default=None)
    ap.add_argument("--prod-ns", type=float, default=5.0)
    ap.add_argument("--no-hmr", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    paths = resolve_paths()
    if args.merge_only:
        merge_results(paths)
        return

    cases = build_md_cases(paths)
    if args.case_ids:
        wanted = set(args.case_ids)
        sel = [c for c in cases if c["case_id"] in wanted]
    else:
        sel = cases[args.slice_start:args.slice_end]

    out_dir = paths.results_dir / "pilot_gate3/md_cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch_root = Path(f"/tmp/feab_md_{job_tag}")
    scratch_root.mkdir(parents=True, exist_ok=True)

    print(f"[04c-md] Running {len(sel)} cases | prod_ns={args.prod_ns} | hmr={not args.no_hmr} | scratch={scratch_root}", flush=True)
    for idx, case in enumerate(sel, start=1):
        cid = case["case_id"]
        out_j = out_dir / f"{cid}.json"
        if out_j.is_file() and not args.overwrite:
            prev = json.loads(out_j.read_text(encoding="utf-8"))
            if prev.get("status") == "OK" and float(prev.get("prod_ns", 0.0)) >= args.prod_ns - 1e-3:
                print(f"  [{idx}/{len(sel)}] SKIP {cid} (already OK, prod_ns={prev.get('prod_ns')})", flush=True)
                continue
        print(f"  [{idx}/{len(sel)}] START {cid} ({case['uniprot_id']} {case['mature_mutation_str']} | {case['matrix_id']} pH={case['pH']} T={case['temp_K']}K)", flush=True)
        res = run_one_case(case, paths, scratch_root, prod_ns=args.prod_ns, use_hmr=not args.no_hmr)
        out_j.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"  [{idx}/{len(sel)}] DONE {cid} | wall={res['wall_sec']}s (prod={res['md_prod_sec']}s) | "
            f"RMSD={res['core_backbone_rmsd_A']}A | dAcid={res['d_acid_O_mean_A']}A | "
            f"NAC55={res['nac_frac_55']} | LacInt={res['lactate_intrusion_rate']} | "
            f"GBSA={res['gbsa_dG_bind_kcal']} | SS={res['n_disulfides']} | pKa_acid={res['acid_pka']}",
            flush=True,
        )

    merge_results(paths)
    shutil.rmtree(scratch_root, ignore_errors=True)


if __name__ == "__main__":
    main()
