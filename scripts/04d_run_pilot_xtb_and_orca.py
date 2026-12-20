#!/usr/bin/env python3
"""Stage 4.3 (F6 Pilot): GFN2-xTB Catalytic Barrier Scans (35 cases x 3 MD snapshots) + 12-case ORCA 5.0.4 r2SCAN-3c DFT Calibration."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

XTB_BIN = "/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/xtb"
ORCA_BIN = "/public/software/orca-5.0.4/orca"
HARTREE_TO_KCAL = 627.5094740631

CATALYTIC_DYAD = {
    "P00720": {"acid": 11, "base": 20},
    "P00698": {"acid": 35, "base": 52},
    "P61626": {"acid": 35, "base": 53},
}
LIG_ANOMERIC_C = "C4"
LIG_GLYCOSIDIC_O = "O2"

BACKBONE_ATOMS = {"N", "H", "HN", "H1", "H2", "H3", "CA", "HA", "HA2", "HA3", "C", "O", "OXT"}
RES_CHARGE = {
    "ASP": -1, "GLU": -1,
    "LYS": 1, "ARG": 1, "HIP": 1,
    "ASH": 0, "GLH": 0, "HIE": 0, "HID": 0, "HIS": 0, "LYN": 0,
    "ALA": 0, "VAL": 0, "LEU": 0, "ILE": 0, "PHE": 0, "TRP": 0, "TYR": 0,
    "SER": 0, "THR": 0, "ASN": 0, "GLN": 0, "MET": 0, "CYS": 0,
}
ATOMIC_Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "CL": 17}

# 12 diverse representative cases for ORCA 5.0.4 r2SCAN-3c DFT calibration
ORCA_CALIB_CASES = [
    "FEAB_WT_P00720_M0_Buffer",
    "FEAB_WT_P00720_M1_AcidJuice",
    "FEAB_MUT_P00720_T157R_M1_AcidJuice",
    "FEAB_MUT_P00720_T157R_M0_Buffer",
    "FEAB_MUT_P00720_T115E_M1_AcidJuice",
    "FEAB_MUT_P00720_N144H_M1_AcidJuice",
    "FEAB_MUT_P00720_S117A_M1_AcidJuice",
    "FEAB_MUT_P00720_A98F_M1_AcidJuice",
    "FEAB_WT_P00698_M4_ColdPasteur",
    "FEAB_MUT_P00698_A49L_M4_ColdPasteur",
    "FEAB_MUT_P00698_I73T_M4_ColdPasteur",
    "FEAB_MUT_P00698_W126Q_M1_AcidJuice",
]


def infer_element(atom) -> str:
    el = ""
    if hasattr(atom, "element") and atom.element:
        el = str(atom.element).strip().upper()
    if el in ATOMIC_Z:
        return el.capitalize() if len(el) > 1 else el
    name = re.sub(r"^\d+", "", atom.name.strip()).upper()
    if name.startswith("CL"):
        return "Cl"
    first = name[0]
    if first in ATOMIC_Z:
        return first
    raise ValueError(f"Cannot infer element for atom name={atom.name}, resname={atom.resname}")


def carve_qm_cluster(snap_pdb: Path, uniprot_id: str, matrix_id: str) -> dict:
    u = mda.Universe(str(snap_pdb))
    dyad = CATALYTIC_DYAD[uniprot_id]
    acid_id, base_id = dyad["acid"], dyad["base"]

    lig_atoms = u.select_atoms("resname LIG")
    assert len(lig_atoms) == 65, f"Expected 65 LIG atoms in {snap_pdb}, got {len(lig_atoms)}"

    # Anchor atoms for neighbor selection
    anchor_sel = u.select_atoms(
        f"(resname LIG and name {LIG_ANOMERIC_C} {LIG_GLYCOSIDIC_O}) or ((resid {acid_id} or resid {base_id}) and not name H*)"
    )
    anchor_xyz = anchor_sel.positions

    # Select catalytic dyad + up to 2 closest 1st-shell non-GLY/PRO/CYX protein residues within 4.2 A of anchor
    prot_res_all = [r for r in u.residues if r.resname not in ("LIG", "WAT", "HOH", "HLA", "LAC", "NA", "CL", "Na+", "Cl-")]
    dyad_res_objs = []
    spectator_cands = []
    for r in prot_res_all:
        rn = r.resname.strip()
        rid = int(r.resid)
        if rid in (acid_id, base_id):
            dyad_res_objs.append(r)
            continue
        if rn in ("GLY", "PRO", "CYX") or rn not in RES_CHARGE:
            continue
        names = set(a.name.strip() for a in r.atoms)
        if "CA" not in names or "CB" not in names:
            continue
        sc_heavy = [a for a in r.atoms if a.name.strip() not in BACKBONE_ATOMS and not a.name.strip().startswith("H")]
        if not sc_heavy:
            continue
        sc_xyz = np.array([a.position for a in sc_heavy])
        d_min = float(np.linalg.norm(sc_xyz[:, None, :] - anchor_xyz[None, :, :], axis=-1).min())
        if d_min <= 4.2:
            spectator_cands.append((d_min, r))
    spectator_cands.sort(key=lambda x: x[0])
    chosen_prot_res = dyad_res_objs + [r for _, r in spectator_cands[:2]]

    atoms_out: list[tuple[str, np.ndarray]] = []  # (elem, xyz)
    frozen_1idx: list[int] = []
    total_charge = 0
    idx_c4 = -1
    idx_o2 = -1
    idx_he2 = -1

    # 1. Add complete LIG (65 atoms, charge -1)
    total_charge += -1
    for a in lig_atoms:
        el = infer_element(a)
        atoms_out.append((el, a.position.astype(float)))
        cur_1 = len(atoms_out)
        an = a.name.strip()
        if an == LIG_ANOMERIC_C:
            idx_c4 = cur_1
        elif an == LIG_GLYCOSIDIC_O:
            idx_o2 = cur_1
    assert idx_c4 > 0 and idx_o2 > 0, f"Missing LIG C4/O2 in {snap_pdb}"

    # 2. Add CB-Hcap sidechains
    included_residues = []
    for r in chosen_prot_res:
        rn = r.resname.strip()
        rid = int(r.resid)
        if rn not in RES_CHARGE:
            continue
        ca_atoms = [a for a in r.atoms if a.name.strip() == "CA"]
        cb_atoms = [a for a in r.atoms if a.name.strip() == "CB"]
        if not ca_atoms or not cb_atoms:
            continue
        ca_pos = ca_atoms[0].position.astype(float)
        cb_pos = cb_atoms[0].position.astype(float)
        vec = ca_pos - cb_pos
        norm = float(np.linalg.norm(vec))
        assert norm > 0.5, f"Degenerate CA-CB in res {rid}"
        hcap_pos = cb_pos + 1.090 * (vec / norm)

        total_charge += RES_CHARGE[rn]
        included_residues.append(f"{rn}{rid}")
        for a in r.atoms:
            an = a.name.strip()
            if an in BACKBONE_ATOMS:
                continue
            el = infer_element(a)
            atoms_out.append((el, a.position.astype(float)))
            cur_1 = len(atoms_out)
            if an == "CB":
                frozen_1idx.append(cur_1)
            if rid == acid_id and rn == "GLH" and an in ("HE2", "HD2"):
                idx_he2 = cur_1
        # Add Hcap and freeze it
        atoms_out.append(("H", hcap_pos))
        frozen_1idx.append(len(atoms_out))

    # 3. Add up to 3 closest WAT molecules within 4.5 A of anchor (STRIP EPW virtual sites!)
    wat_cands = []
    for r in u.residues:
        if r.resname.strip() not in ("WAT", "HOH"):
            continue
        o_atoms = [a for a in r.atoms if a.name.strip() in ("O", "OW")]
        if not o_atoms:
            continue
        d_min = float(np.linalg.norm(o_atoms[0].position[None, :] - anchor_xyz, axis=-1).min())
        if d_min <= 4.5:
            wat_cands.append((d_min, r))
    wat_cands.sort(key=lambda x: x[0])
    n_wat_inc = 0
    for _, r in wat_cands[:3]:
        real_wat = [a for a in r.atoms if a.name.strip() != "EPW" and not a.name.strip().startswith("EP")]
        if len(real_wat) != 3:
            continue
        for a in real_wat:
            atoms_out.append((infer_element(a), a.position.astype(float)))
        n_wat_inc += 1

    # 4. For M1_AcidJuice, include closest HLA (charge 0) or LAC (charge -1) within 5.5 A of anchor
    n_cosol_inc = 0
    cosol_type = "NONE"
    if matrix_id == "M1_AcidJuice":
        cos_cands = []
        for r in u.residues:
            rn = r.resname.strip()
            if rn not in ("HLA", "LAC"):
                continue
            hv = [a for a in r.atoms if not a.name.strip().startswith("H")]
            if not hv:
                continue
            hv_xyz = np.array([a.position for a in hv])
            d_min = float(np.linalg.norm(hv_xyz[:, None, :] - anchor_xyz[None, :, :], axis=-1).min())
            if d_min <= 5.5:
                cos_cands.append((d_min, rn, r))
        if cos_cands:
            cos_cands.sort(key=lambda x: x[0])
            _, rn, r = cos_cands[0]
            if rn == "LAC":
                total_charge += -1
            for a in r.atoms:
                atoms_out.append((infer_element(a), a.position.astype(float)))
            n_cosol_inc = 1
            cosol_type = rn

    # Strict even-electron closed-shell check
    z_sum = sum(ATOMIC_Z[el.upper()] for el, _ in atoms_out)
    n_elec = z_sum - total_charge
    assert n_elec % 2 == 0, f"Odd electron count ({n_elec}) for {snap_pdb}: Z={z_sum}, Q={total_charge}, res={included_residues}"

    r_co_init = float(np.linalg.norm(atoms_out[idx_c4 - 1][1] - atoms_out[idx_o2 - 1][1]))
    r_ho_init = float(np.linalg.norm(atoms_out[idx_he2 - 1][1] - atoms_out[idx_o2 - 1][1])) if idx_he2 > 0 else float("nan")

    return {
        "atoms": atoms_out,
        "charge": int(total_charge),
        "n_atoms": len(atoms_out),
        "n_elec": int(n_elec),
        "frozen_1idx": sorted(set(frozen_1idx)),
        "idx_c4": idx_c4,
        "idx_o2": idx_o2,
        "idx_he2": idx_he2,
        "r_co_init": r_co_init,
        "r_ho_init": r_ho_init,
        "included_residues": included_residues,
        "n_wat": n_wat_inc,
        "cosol_included": cosol_type,
    }


def write_xyz(path: Path, atoms: list[tuple[str, np.ndarray]], comment: str = "") -> None:
    lines = [f"{len(atoms)}\n", f"{comment}\n"]
    for el, xyz in atoms:
        lines.append(f"{el:<2s} {xyz[0]:14.8f} {xyz[1]:14.8f} {xyz[2]:14.8f}\n")
    path.write_text("".join(lines), encoding="utf-8")


def parse_xtbscan_log(log_path: Path) -> list[tuple[float, list[tuple[str, np.ndarray]]]]:
    lines = log_path.read_text(encoding="utf-8").splitlines()
    frames = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        n_at = int(s)
        comment = lines[i + 1]
        m = re.search(r"energy:\s*([-\d.Ee+]+)", comment)
        if not m:
            m = re.search(r"([-\d]+\.\d+)", comment)
        energy = float(m.group(1))
        atoms = []
        for j in range(n_at):
            parts = lines[i + 2 + j].split()
            atoms.append((parts[0], np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=float)))
        frames.append((energy, atoms))
        i += n_at + 2
    return frames


def run_xtb_scan_one(cluster: dict, workdir: Path, n_steps: int = 10) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    xyz_in = workdir / "cluster.xyz"
    write_xyz(xyz_in, cluster["atoms"], f"Q={cluster['charge']} n_atoms={cluster['n_atoms']}")

    frozen_str = ",".join(str(i) for i in cluster["frozen_1idx"])
    r_co_start = max(1.38, min(1.55, cluster["r_co_init"]))
    # Uniform glycosidic C1-O4 cleavage coordinate across all variants + concerted H-transfer when GLH proton is within 5.5 A
    use_concerted = bool(cluster["idx_he2"] > 0 and np.isfinite(cluster["r_ho_init"]) and cluster["r_ho_init"] <= 5.5)
    scan_lines = [
        "$constrain",
        "  force constant=1.0",
        f"  atoms: {frozen_str}",
        "$scan",
        "  mode=concerted",
        f"  distance: {cluster['idx_c4']}, {cluster['idx_o2']}, {r_co_start:.3f}; {r_co_start:.3f}, 2.450, {n_steps}",
    ]
    if use_concerted:
        r_ho_start = max(1.05, cluster["r_ho_init"])
        scan_lines.append(f"  distance: {cluster['idx_he2']}, {cluster['idx_o2']}, {r_ho_start:.3f}; {r_ho_start:.3f}, 1.050, {n_steps}")
    scan_lines.append("$end\n")
    (workdir / "scan.inp").write_text("\n".join(scan_lines), encoding="utf-8")

    cmd = [
        XTB_BIN, "cluster.xyz",
        "--opt", "loose",
        "--gfn", "2",
        "--alpb", "water",
        "--chrg", str(cluster["charge"]),
        "--uhf", "0",
        "--input", "scan.inp",
        "--iterations", "300",
    ]
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, timeout=600)
    elapsed = time.time() - t0
    scan_log = workdir / "xtbscan.log"
    if res.returncode != 0 or not scan_log.is_file() or scan_log.stat().st_size == 0:
        raise RuntimeError(f"xTB scan failed (rc={res.returncode}):\n{res.stdout[-1200:]}\n{res.stderr[-800:]}")

    frames = parse_xtbscan_log(scan_log)
    assert len(frames) >= 4, f"Too few xtbscan frames: {len(frames)}"
    energies = np.array([e for e, _ in frames], dtype=float)
    e0 = float(energies[0])
    # Barrier is max energy along scan relative to relaxed reactant step 0
    ts_idx = int(np.argmax(energies))
    if ts_idx == 0:
        ts_idx = int(np.argmax(energies[1:])) + 1
    de_kcal = float((energies[ts_idx] - e0) * HARTREE_TO_KCAL)
    return {
        "n_scan_frames": len(frames),
        "use_concerted_pt": use_concerted,
        "e_rs_eh": e0,
        "e_ts_eh": float(energies[ts_idx]),
        "ts_step_idx": ts_idx,
        "dE_barrier_kcal": round(de_kcal, 3),
        "rs_atoms": frames[0][1],
        "ts_atoms": frames[ts_idx][1],
        "wall_sec": round(elapsed, 2),
    }


def compute_propka_prot_cost(row: pd.Series) -> float:
    if not bool(row["catalytic_dyad_intact"]):
        return float("nan")
    ph = float(row["pH"])
    tk = float(row["temp_K"])
    rt_ln10 = 0.001987204 * tk * math.log(10.0)
    pka_a = float(row["acid_pka"])
    pka_b = float(row["base_pka"])
    if not (np.isfinite(pka_a) and np.isfinite(pka_b)):
        return float("nan")
    # Cost to keep catalytic acid protonated (GLH) and catalytic base deprotonated (ASP)
    cost_acid = rt_ln10 * math.log10(1.0 + 10.0 ** (ph - pka_a))
    cost_base = rt_ln10 * math.log10(1.0 + 10.0 ** (pka_b - ph))
    return round(float(cost_acid + cost_base), 4)


def run_xtb_mode(paths, slice_start: int, slice_end: int, overwrite: bool) -> None:
    md_df = pd.read_parquet(paths.results_dir / "pilot_gate3/pilot_f5_md_metrics.parquet")
    md_df = md_df.sort_values(["is_wt", "case_id"], ascending=[False, True]).reset_index(drop=True)
    sel = md_df.iloc[slice_start:slice_end]

    out_dir = paths.results_dir / "pilot_gate3/xtb_cases"
    geom_root = paths.xtb_dir / "pilot_geoms"
    out_dir.mkdir(parents=True, exist_ok=True)
    geom_root.mkdir(parents=True, exist_ok=True)

    job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch = Path(f"/tmp/feab_xtb_{job_tag}")
    scratch.mkdir(parents=True, exist_ok=True)

    print(f"[04d-xtb] Running slice [{slice_start}:{slice_end}] ({len(sel)} cases) on {scratch}", flush=True)
    try:
        for idx, (_, row) in enumerate(sel.iterrows(), start=1):
            cid = str(row["case_id"])
            out_j = out_dir / f"{cid}.json"
            if out_j.is_file() and not overwrite:
                prev = json.loads(out_j.read_text(encoding="utf-8"))
                if prev.get("status") == "OK":
                    print(f"  [{idx}/{len(sel)}] SKIP {cid} (already OK)", flush=True)
                    continue
            snap_dir = Path(row["qm_snapshot_dir"])
            snap_results = []
            best_snap = None
            t_case0 = time.time()
            for si in (1, 2, 3):
                spdb = snap_dir / f"snap_{si}.pdb"
                assert spdb.is_file(), f"Missing snapshot {spdb}"
                clust = carve_qm_cluster(spdb, str(row["uniprot_id"]), str(row["matrix_id"]))
                wdir = scratch / f"{cid}_s{si}"
                if wdir.exists():
                    shutil.rmtree(wdir, ignore_errors=True)
                try:
                    sc = run_xtb_scan_one(clust, wdir, n_steps=10)
                    snap_results.append({
                        "snap": si,
                        "n_atoms": clust["n_atoms"],
                        "charge": clust["charge"],
                        "n_wat": clust["n_wat"],
                        "cosol": clust["cosol_included"],
                        "use_concerted_pt": sc["use_concerted_pt"],
                        "dE_barrier_kcal": sc["dE_barrier_kcal"],
                        "e_rs_eh": sc["e_rs_eh"],
                        "e_ts_eh": sc["e_ts_eh"],
                        "ts_step_idx": sc["ts_step_idx"],
                        "wall_sec": sc["wall_sec"],
                    })
                    # Save lowest-barrier valid snapshot RS/TS geometry for ORCA calibration
                    if best_snap is None or sc["dE_barrier_kcal"] < best_snap["dE_barrier_kcal"]:
                        best_snap = {
                            "snap": si,
                            "charge": clust["charge"],
                            "n_atoms": clust["n_atoms"],
                            "dE_barrier_kcal": sc["dE_barrier_kcal"],
                            "e_rs_eh": sc["e_rs_eh"],
                            "e_ts_eh": sc["e_ts_eh"],
                            "rs_atoms": sc["rs_atoms"],
                            "ts_atoms": sc["ts_atoms"],
                        }
                finally:
                    shutil.rmtree(wdir, ignore_errors=True)

            # Save best snapshot RS & TS .xyz geometries
            c_geom_dir = geom_root / cid
            c_geom_dir.mkdir(parents=True, exist_ok=True)
            write_xyz(c_geom_dir / "rs.xyz", best_snap["rs_atoms"], f"{cid} snap={best_snap['snap']} Q={best_snap['charge']} RS")
            write_xyz(c_geom_dir / "ts.xyz", best_snap["ts_atoms"], f"{cid} snap={best_snap['snap']} Q={best_snap['charge']} TS")

            des = [r["dE_barrier_kcal"] for r in snap_results]
            prot_cost = compute_propka_prot_cost(row)
            mean_de = round(float(np.mean(des)), 3)
            min_de = round(float(np.min(des)), 3)
            # Apparent barrier includes pH active-state protonation cost (NaN if dyad mutated e.g. E35A)
            app_de = round(float(mean_de + prot_cost), 3) if np.isfinite(prot_cost) else float("nan")

            rec = {
                "status": "OK",
                "case_id": cid,
                "record_id": str(row["record_id"]),
                "uniprot_id": str(row["uniprot_id"]),
                "mature_mutation_str": str(row["mature_mutation_str"]),
                "matrix_id": str(row["matrix_id"]),
                "pH": float(row["pH"]),
                "temp_K": float(row["temp_K"]),
                "is_wt": bool(row["is_wt"]),
                "catalytic_dyad_intact": bool(row["catalytic_dyad_intact"]),
                "n_snapshots_ok": len(snap_results),
                "qm_n_atoms_mean": round(float(np.mean([r["n_atoms"] for r in snap_results])), 1),
                "best_snap_idx": best_snap["snap"],
                "best_snap_charge": best_snap["charge"],
                "best_snap_n_atoms": best_snap["n_atoms"],
                "best_snap_dE_xtb_kcal": best_snap["dE_barrier_kcal"],
                "xtb_dE_mean_kcal": mean_de,
                "xtb_dE_sd_kcal": round(float(np.std(des)), 3),
                "xtb_dE_min_kcal": min_de,
                "propka_dG_prot_cost_kcal": prot_cost,
                "xtb_dG_app_kcal": app_de,
                "any_concerted_pt": any(r["use_concerted_pt"] for r in snap_results),
                "any_cosol_in_qm": any(r["cosol"] != "NONE" for r in snap_results),
                "rs_xyz": str(c_geom_dir / "rs.xyz"),
                "ts_xyz": str(c_geom_dir / "ts.xyz"),
                "snap_details": snap_results,
                "wall_sec": round(time.time() - t_case0, 2),
            }
            out_j.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"  [{idx}/{len(sel)}] DONE {cid} | nAt={rec['qm_n_atoms_mean']} | "
                f"dE_xTB={mean_de:.2f}±{rec['xtb_dE_sd_kcal']:.2f} | protCost={prot_cost} | "
                f"dG_app={app_de} | wall={rec['wall_sec']}s",
                flush=True,
            )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run_orca_sp(xyz_path: Path, charge: int, workdir: Path, nprocs: int) -> tuple[float, float]:
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(xyz_path, workdir / "geom.xyz")
    inp = (
        f"! r2SCAN-3c CPCM(Water) TightSCF\n"
        f"%pal nprocs {nprocs} end\n"
        f"%maxcore 2000\n"
        f"%scf MaxIter 200 end\n"
        f"* xyzfile {charge} 1 geom.xyz\n"
    )
    (workdir / "sp.inp").write_text(inp, encoding="utf-8")
    t0 = time.time()
    res = subprocess.run([ORCA_BIN, "sp.inp"], cwd=str(workdir), capture_output=True, text=True, timeout=1800)
    elapsed = time.time() - t0
    if res.returncode != 0 or "ORCA TERMINATED NORMALLY" not in res.stdout:
        raise RuntimeError(f"ORCA SP failed (rc={res.returncode}):\n{res.stdout[-1500:]}\n{res.stderr[-800:]}")
    m = re.findall(r"FINAL SINGLE POINT ENERGY\s+([-\d.]+)", res.stdout)
    assert m, "FINAL SINGLE POINT ENERGY not found in ORCA output"
    return float(m[-1]), round(elapsed, 2)


def run_orca_mode(paths, slice_start: int, slice_end: int, nprocs: int, overwrite: bool) -> None:
    xtb_dir = paths.results_dir / "pilot_gate3/xtb_cases"
    orca_dir = paths.results_dir / "pilot_gate3/orca_cases"
    orca_dir.mkdir(parents=True, exist_ok=True)

    sel = ORCA_CALIB_CASES[slice_start:slice_end]
    job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch = Path(f"/tmp/feab_orca_{job_tag}")
    scratch.mkdir(parents=True, exist_ok=True)

    print(f"[04d-orca] Running ORCA r2SCAN-3c calibration slice [{slice_start}:{slice_end}] ({len(sel)} cases, nprocs={nprocs})", flush=True)
    try:
        for idx, cid in enumerate(sel, start=1):
            out_j = orca_dir / f"{cid}.json"
            if out_j.is_file() and not overwrite:
                prev = json.loads(out_j.read_text(encoding="utf-8"))
                if prev.get("status") == "OK":
                    print(f"  [{idx}/{len(sel)}] SKIP {cid} (already OK)", flush=True)
                    continue
            xtb_j = xtb_dir / f"{cid}.json"
            assert xtb_j.is_file(), f"Missing xTB output for ORCA calibration case {cid}"
            xrec = json.loads(xtb_j.read_text(encoding="utf-8"))
            q = int(xrec["best_snap_charge"])
            rs_xyz = Path(xrec["rs_xyz"])
            ts_xyz = Path(xrec["ts_xyz"])
            assert rs_xyz.is_file() and ts_xyz.is_file()

            w_rs = scratch / f"{cid}_rs"
            w_ts = scratch / f"{cid}_ts"
            try:
                e_rs, t_rs = run_orca_sp(rs_xyz, q, w_rs, nprocs=nprocs)
                e_ts, t_ts = run_orca_sp(ts_xyz, q, w_ts, nprocs=nprocs)
            finally:
                shutil.rmtree(w_rs, ignore_errors=True)
                shutil.rmtree(w_ts, ignore_errors=True)

            de_orca = round(float((e_ts - e_rs) * HARTREE_TO_KCAL), 3)
            de_xtb = float(xrec["best_snap_dE_xtb_kcal"])
            rec = {
                "status": "OK",
                "case_id": cid,
                "uniprot_id": xrec["uniprot_id"],
                "mature_mutation_str": xrec["mature_mutation_str"],
                "matrix_id": xrec["matrix_id"],
                "charge": q,
                "n_atoms": xrec["best_snap_n_atoms"],
                "e_rs_orca_eh": e_rs,
                "e_ts_orca_eh": e_ts,
                "dE_orca_r2scan3c_kcal": de_orca,
                "dE_xtb_best_kcal": de_xtb,
                "abs_err_kcal": round(abs(de_xtb - de_orca), 3),
                "rs_wall_sec": t_rs,
                "ts_wall_sec": t_ts,
            }
            out_j.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"  [{idx}/{len(sel)}] DONE {cid} | nAt={rec['n_atoms']} Q={q} | "
                f"dE_xTB={de_xtb:.2f} vs dE_ORCA={de_orca:.2f} kcal/mol | wall={t_rs+t_ts:.1f}s",
                flush=True,
            )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def merge_xtb_and_orca(paths) -> None:
    xtb_files = sorted((paths.results_dir / "pilot_gate3/xtb_cases").glob("*.json"))
    xrows = []
    for p in xtb_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        d.pop("snap_details", None)
        xrows.append(d)
    xdf = pd.DataFrame(xrows)
    wt = xdf[xdf["is_wt"] == True].set_index(["uniprot_id", "matrix_id"])
    for col, dcol in [("xtb_dE_mean_kcal", "delta_xtb_dE_vs_wt"), ("xtb_dG_app_kcal", "delta_xtb_dG_app_vs_wt")]:
        vals = []
        for _, r in xdf.iterrows():
            k = (r["uniprot_id"], r["matrix_id"])
            if k in wt.index and pd.notna(r[col]) and pd.notna(wt.loc[k, col]):
                vals.append(round(float(r[col]) - float(wt.loc[k, col]), 4))
            else:
                vals.append(float("nan"))
        xdf[dcol] = vals
    out_x = paths.results_dir / "pilot_gate3/pilot_f6_xtb_metrics.parquet"
    xdf.to_parquet(out_x, index=False)
    xdf.to_csv(paths.results_dir / "pilot_gate3/pilot_f6_xtb_metrics.tsv", sep="\t", index=False)
    print(f"[04d-merge] Merged {len(xdf)} xTB cases -> {out_x}")

    orca_files = sorted((paths.results_dir / "pilot_gate3/orca_cases").glob("*.json"))
    if orca_files:
        odf = pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in orca_files])
        out_o = paths.results_dir / "pilot_gate3/pilot_f6_orca_calibration.parquet"
        odf.to_parquet(out_o, index=False)
        odf.to_csv(paths.results_dir / "pilot_gate3/pilot_f6_orca_calibration.tsv", sep="\t", index=False)
        rho, pval = spearmanr(odf["dE_xtb_best_kcal"], odf["dE_orca_r2scan3c_kcal"])
        mae = float(np.mean(np.abs(odf["dE_xtb_best_kcal"] - odf["dE_orca_r2scan3c_kcal"])))
        # Also compute centered MAE (relative barrier ddE error, which is what matters for variant ranking!)
        xtb_rel = odf["dE_xtb_best_kcal"] - odf["dE_xtb_best_kcal"].mean()
        orca_rel = odf["dE_orca_r2scan3c_kcal"] - odf["dE_orca_r2scan3c_kcal"].mean()
        rel_mae = float(np.mean(np.abs(xtb_rel - orca_rel)))
        summary = {
            "n_orca_cases": len(odf),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(pval),
            "raw_mae_kcal": round(mae, 3),
            "relative_ddE_mae_kcal": round(rel_mae, 3),
            "gate3_calib_pass_rho_ge_070": bool(rho >= 0.70),
        }
        (paths.results_dir / "pilot_gate3/pilot_f6_orca_calib_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[04d-merge] ORCA calibration n={len(odf)} | Spearman={rho:.4f} (p={pval:.3e}) | raw MAE={mae:.2f} | rel ddE MAE={rel_mae:.2f} kcal/mol")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["xtb", "orca", "merge"], required=True)
    ap.add_argument("--slice-start", type=int, default=0)
    ap.add_argument("--slice-end", type=int, default=35)
    ap.add_argument("--nprocs", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    paths = resolve_paths()
    if args.mode == "xtb":
        run_xtb_mode(paths, args.slice_start, args.slice_end, args.overwrite)
    elif args.mode == "orca":
        run_orca_mode(paths, args.slice_start, args.slice_end, args.nprocs, args.overwrite)
    else:
        merge_xtb_and_orca(paths)


if __name__ == "__main__":
    main()
