#!/usr/bin/env python3
"""Phase 5 (F6 Full): GFN2-xTB catalytic gate for 57 new MD cases (+35 Pilot = 92 total) + Top-15 new ORCA 5.0.4 r2SCAN-3c DFT refinements (+12 Pilot = 27 total)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

_spec = importlib.util.spec_from_file_location("m04d", ROOT / "scripts/04d_run_pilot_xtb_and_orca.py")
m04d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m04d)


def run_xtb_new(paths, slice_start: int, slice_end: int, overwrite: bool) -> None:
    md_df = pd.read_parquet(paths.results_dir / "f4_f6_full/f5_full_md_metrics.parquet")
    new_md = md_df[md_df["md_batch"] == "phase5_full_3ns"].sort_values(["is_wt", "uniprot_id", "matrix_id", "case_id"], ascending=[False, True, True, True]).reset_index(drop=True)
    sel = new_md.iloc[slice_start:slice_end]

    out_dir = paths.results_dir / "f4_f6_full/xtb_cases"
    geom_root = paths.xtb_dir / "f6_full_geoms"
    out_dir.mkdir(parents=True, exist_ok=True)
    geom_root.mkdir(parents=True, exist_ok=True)

    job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch = Path(f"/tmp/feab_f6xtb_{job_tag}")
    scratch.mkdir(parents=True, exist_ok=True)

    print(f"[05d-xtb] Running slice [{slice_start}:{slice_end}] ({len(sel)}/{len(new_md)} new MD cases)", flush=True)
    try:
        for idx, (_, row) in enumerate(sel.iterrows(), start=1):
            cid = str(row["case_id"])
            out_j = out_dir / f"{cid}.json"
            if out_j.is_file() and not overwrite:
                if json.loads(out_j.read_text(encoding="utf-8")).get("status") == "OK":
                    print(f"  [{idx}/{len(sel)}] SKIP {cid}", flush=True)
                    continue
            snap_dir = Path(row["qm_snapshot_dir"])
            spdb = snap_dir / "snap_1.pdb"
            assert spdb.is_file(), f"Missing snap_1.pdb in {snap_dir}"
            t0 = time.time()
            clust = m04d.carve_qm_cluster(spdb, str(row["uniprot_id"]), str(row["matrix_id"]))
            wdir = scratch / cid
            if wdir.exists():
                shutil.rmtree(wdir, ignore_errors=True)
            try:
                sc = m04d.run_xtb_scan_one(clust, wdir, n_steps=10)
            finally:
                shutil.rmtree(wdir, ignore_errors=True)

            c_geom = geom_root / cid
            c_geom.mkdir(parents=True, exist_ok=True)
            m04d.write_xyz(c_geom / "rs.xyz", sc["rs_atoms"], f"{cid} snap=1 Q={clust['charge']} RS")
            m04d.write_xyz(c_geom / "ts.xyz", sc["ts_atoms"], f"{cid} snap=1 Q={clust['charge']} TS")

            prot_cost = m04d.compute_propka_prot_cost(row)
            de = float(sc["dE_barrier_kcal"])
            app_de = round(de + prot_cost, 3) if np.isfinite(prot_cost) else float("nan")

            rec = {
                "status": "OK",
                "xtb_batch": "phase5_f6_1snap",
                "case_id": cid,
                "record_id": str(row["record_id"]),
                "uniprot_id": str(row["uniprot_id"]),
                "mature_mutation_str": str(row["mature_mutation_str"]),
                "matrix_id": str(row["matrix_id"]),
                "pH": float(row["pH"]),
                "temp_K": float(row["temp_K"]),
                "is_wt": bool(row["is_wt"]),
                "catalytic_dyad_intact": bool(row["catalytic_dyad_intact"]),
                "n_snapshots_ok": 1,
                "qm_n_atoms_mean": float(clust["n_atoms"]),
                "best_snap_idx": 1,
                "best_snap_charge": int(clust["charge"]),
                "best_snap_n_atoms": int(clust["n_atoms"]),
                "best_snap_dE_xtb_kcal": de,
                "xtb_dE_mean_kcal": de,
                "xtb_dE_sd_kcal": 0.0,
                "xtb_dE_min_kcal": de,
                "propka_dG_prot_cost_kcal": prot_cost,
                "xtb_dG_app_kcal": app_de,
                "any_concerted_pt": bool(sc["use_concerted_pt"]),
                "any_cosol_in_qm": bool(clust["cosol_included"] != "NONE"),
                "rs_xyz": str(c_geom / "rs.xyz"),
                "ts_xyz": str(c_geom / "ts.xyz"),
                "wall_sec": round(time.time() - t0, 2),
            }
            out_j.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"  [{idx}/{len(sel)}] DONE {cid} | nAt={clust['n_atoms']} Q={clust['charge']} | "
                f"dE_xTB={de:.2f} | protCost={prot_cost} | dG_app={app_de} | wall={rec['wall_sec']}s",
                flush=True,
            )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def select_orca15(paths) -> list[str]:
    fdir = paths.results_dir / "f4_f6_full"
    xdir = fdir / "xtb_cases"
    xdf = pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in sorted(xdir.glob("*.json"))])
    recs = pd.read_parquet(fdir / "f4_full_records_panel.parquet")[["record_id", "tier1_consensus_all", "evidgnn_epistemic_std"]]
    xdf = xdf.merge(recs, on="record_id", how="left")

    chosen: list[str] = []
    # 1. P61626 (5): WT M0 + WT M1 + 3 M1_AcidJuice mutants (highest Tier-1 & epistemic std)
    for wt_id in ("FEAB_WT_P61626_M0_Buffer", "FEAB_WT_P61626_M1_AcidJuice"):
        if wt_id in set(xdf["case_id"]):
            chosen.append(wt_id)
    hly_m = xdf[(xdf["uniprot_id"] == "P61626") & (~xdf["is_wt"]) & (xdf["matrix_id"] == "M1_AcidJuice")].sort_values("tier1_consensus_all", ascending=False)
    for cid in hly_m["case_id"].tolist()[:3]:
        if cid not in chosen:
            chosen.append(cid)

    # 2. P00698 HEWL M4_ColdPasteur (5): top-3 highest Tier-1 + bottom-2 lowest Tier-1 (full dynamic range!)
    h4 = xdf[(xdf["uniprot_id"] == "P00698") & (~xdf["is_wt"]) & (xdf["matrix_id"] == "M4_ColdPasteur")].sort_values("tier1_consensus_all", ascending=False)
    h4_cids = h4["case_id"].tolist()
    for cid in (h4_cids[:3] + h4_cids[-2:]):
        if cid not in chosen:
            chosen.append(cid)

    # 3. P00720 T4L M1_AcidJuice (5): top-3 highest Tier-1 + 2 highest epistemic uncertainty
    t4 = xdf[(xdf["uniprot_id"] == "P00720") & (~xdf["is_wt"]) & (xdf["matrix_id"] == "M1_AcidJuice")]
    t4_top = t4.sort_values("tier1_consensus_all", ascending=False)["case_id"].tolist()[:3]
    t4_unc = t4[~t4["case_id"].isin(t4_top)].sort_values("evidgnn_epistemic_std", ascending=False)["case_id"].tolist()[:2]
    for cid in (t4_top + t4_unc):
        if cid not in chosen:
            chosen.append(cid)

    # Backfill if < 15
    if len(chosen) < 15:
        for cid in xdf["case_id"].tolist():
            if cid not in chosen:
                chosen.append(cid)
            if len(chosen) >= 15:
                break
    chosen = chosen[:15]
    (fdir / "f6_new_orca15_manifest.json").write_text(json.dumps({"cases": chosen}, indent=2), encoding="utf-8")
    print(f"[05d-select-orca] Selected {len(chosen)} new ORCA finalists: {chosen}")
    return chosen


def run_orca_new(paths, slice_start: int, slice_end: int, nprocs: int, overwrite: bool) -> None:
    fdir = paths.results_dir / "f4_f6_full"
    man_p = fdir / "f6_new_orca15_manifest.json"
    if not man_p.is_file():
        cases = select_orca15(paths)
    else:
        cases = json.loads(man_p.read_text(encoding="utf-8"))["cases"]
    sel = cases[slice_start:slice_end]

    xdir = fdir / "xtb_cases"
    odir = fdir / "orca_cases"
    odir.mkdir(parents=True, exist_ok=True)
    job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch = Path(f"/tmp/feab_f6orca_{job_tag}")
    scratch.mkdir(parents=True, exist_ok=True)

    print(f"[05d-orca] Running ORCA r2SCAN-3c slice [{slice_start}:{slice_end}] ({len(sel)} cases, nprocs={nprocs})", flush=True)
    try:
        for idx, cid in enumerate(sel, start=1):
            out_j = odir / f"{cid}.json"
            if out_j.is_file() and not overwrite:
                if json.loads(out_j.read_text(encoding="utf-8")).get("status") == "OK":
                    print(f"  [{idx}/{len(sel)}] SKIP {cid}", flush=True)
                    continue
            xrec = json.loads((xdir / f"{cid}.json").read_text(encoding="utf-8"))
            q = int(xrec["best_snap_charge"])
            rs_xyz, ts_xyz = Path(xrec["rs_xyz"]), Path(xrec["ts_xyz"])
            w_rs, w_ts = scratch / f"{cid}_rs", scratch / f"{cid}_ts"
            try:
                e_rs, t_rs = m04d.run_orca_sp(rs_xyz, q, w_rs, nprocs=nprocs)
                e_ts, t_ts = m04d.run_orca_sp(ts_xyz, q, w_ts, nprocs=nprocs)
            finally:
                shutil.rmtree(w_rs, ignore_errors=True)
                shutil.rmtree(w_ts, ignore_errors=True)

            de_orca = round(float((e_ts - e_rs) * m04d.HARTREE_TO_KCAL), 3)
            de_xtb = float(xrec["best_snap_dE_xtb_kcal"])
            rec = {
                "status": "OK",
                "orca_batch": "phase5_f6_top15",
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
            print(f"  [{idx}/{len(sel)}] DONE {cid} | nAt={rec['n_atoms']} Q={q} | dE_xTB={de_xtb:.2f} vs dE_ORCA={de_orca:.2f} | wall={t_rs+t_ts:.1f}s", flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def merge_all(paths) -> None:
    fdir = paths.results_dir / "f4_f6_full"
    # Merge xTB: 35 Pilot + 57 New = 92
    xrows = []
    for tag, d in [("phase4_pilot_3snap", paths.results_dir / "pilot_gate3/xtb_cases"), ("phase5_f6_1snap", fdir / "xtb_cases")]:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            rec.pop("snap_details", None)
            rec["xtb_batch"] = tag
            xrows.append(rec)
    xdf = pd.DataFrame(xrows).drop_duplicates(subset=["case_id"], keep="last").sort_values(["is_wt", "uniprot_id", "matrix_id", "case_id"], ascending=[False, True, True, True]).reset_index(drop=True)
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
    xdf.to_parquet(fdir / "f6_full_xtb_metrics.parquet", index=False)
    xdf.to_csv(fdir / "f6_full_xtb_metrics.tsv", sep="\t", index=False)
    print(f"[05d-merge] Merged {len(xdf)} total GFN2-xTB cases -> f6_full_xtb_metrics.parquet")

    # Merge ORCA: 12 Pilot + 15 New = 27
    orows = []
    for tag, d in [("phase4_pilot_12", paths.results_dir / "pilot_gate3/orca_cases"), ("phase5_f6_top15", fdir / "orca_cases")]:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            rec["orca_batch"] = tag
            orows.append(rec)
    odf = pd.DataFrame(orows).drop_duplicates(subset=["case_id"], keep="last").sort_values(["uniprot_id", "matrix_id", "case_id"]).reset_index(drop=True)
    odf.to_parquet(fdir / "f6_full_orca_dft.parquet", index=False)
    odf.to_csv(fdir / "f6_full_orca_dft.tsv", sep="\t", index=False)
    rho, sp = spearmanr(odf["dE_xtb_best_kcal"], odf["dE_orca_r2scan3c_kcal"])
    pr, pp = pearsonr(odf["dE_xtb_best_kcal"], odf["dE_orca_r2scan3c_kcal"])
    raw_mae = float(np.mean(np.abs(odf["dE_xtb_best_kcal"] - odf["dE_orca_r2scan3c_kcal"])))
    rel_mae = float(np.mean(np.abs((odf["dE_xtb_best_kcal"] - odf["dE_xtb_best_kcal"].mean()) - (odf["dE_orca_r2scan3c_kcal"] - odf["dE_orca_r2scan3c_kcal"].mean()))))
    calib = {
        "n_orca_total": len(odf),
        "by_enzyme": {k: int(v) for k, v in odf["uniprot_id"].value_counts().items()},
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(sp),
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(pp),
        "raw_mae_kcal": round(raw_mae, 3),
        "relative_ddE_mae_kcal": round(rel_mae, 3),
    }
    (fdir / "f6_full_orca_calib_summary.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
    print(f"[05d-merge] Merged {len(odf)} ORCA r2SCAN-3c DFT cases | Spearman={rho:.4f} (p={sp:.2e}) | Pearson={pr:.4f} | rel MAE={rel_mae:.2f} kcal/mol")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["xtb", "select-orca", "orca", "merge"], required=True)
    ap.add_argument("--slice-start", type=int, default=0)
    ap.add_argument("--slice-end", type=int, default=60)
    ap.add_argument("--nprocs", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    paths = resolve_paths()
    if args.mode == "xtb":
        run_xtb_new(paths, args.slice_start, args.slice_end, args.overwrite)
    elif args.mode == "select-orca":
        select_orca15(paths)
    elif args.mode == "orca":
        run_orca_new(paths, args.slice_start, args.slice_end, args.nprocs, args.overwrite)
    else:
        merge_all(paths)


if __name__ == "__main__":
    main()
