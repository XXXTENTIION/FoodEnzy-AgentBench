#!/usr/bin/env python3
"""Phase 5 (F5 Full): Run 57 new 3.0 ns explicit food-matrix Amber24 MD runs (+35 Pilot 5.0 ns = 92 total) across P00720, P00698, P61626."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

# Dynamically import battle-tested 04c MD engine functions
_spec = importlib.util.spec_from_file_location("m04c", ROOT / "scripts/04c_run_pilot_matrix_md.py")
m04c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m04c)


def build_new_md_cases(paths) -> list[dict]:
    f4_rec = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_full_records_panel.parquet")
    b2 = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_full_boltz2_metrics.parquet")
    cif_map = {(str(r["uniprot_id"]), str(r["mature_mutation_str"])): str(r["holo_cif"]) for _, r in b2.iterrows()}

    cases: list[dict] = [
        {"case_id": "FEAB_WT_P61626_M0_Buffer", "record_id": "WT_P61626_M0", "uniprot_id": "P61626", "mature_mutation_str": "WT", "matrix_id": "M0_Buffer", "pH": 6.5, "temp_K": 298.15, "is_wt": True},
        {"case_id": "FEAB_WT_P61626_M1_AcidJuice", "record_id": "WT_P61626_M1", "uniprot_id": "P61626", "mature_mutation_str": "WT", "matrix_id": "M1_AcidJuice", "pH": 2.7, "temp_K": 298.15, "is_wt": True},
    ]
    sub = f4_rec[f4_rec["md_source"] == "phase5_3ns"].sort_values(["uniprot_id", "matrix_id", "record_id"]).reset_index(drop=True)
    for _, r in sub.iterrows():
        ph_val = float(r["pH"]) if pd.notna(r["pH"]) else 7.0
        mid = str(r["matrix_id"])
        tk = 338.15 if mid == "M4_ColdPasteur" else 298.15
        cases.append({
            "case_id": str(r["record_id"]),
            "record_id": str(r["record_id"]),
            "uniprot_id": str(r["uniprot_id"]),
            "mature_mutation_str": str(r["mature_mutation_str"]),
            "matrix_id": mid,
            "pH": ph_val,
            "temp_K": tk,
            "is_wt": False,
        })
    for c in cases:
        key = (c["uniprot_id"], c["mature_mutation_str"])
        assert key in cif_map, f"Missing Boltz-2 Holo CIF for {key}"
        c["holo_cif"] = cif_map[key]
    return cases


def merge_full_md(paths) -> None:
    pilot_dir = paths.results_dir / "pilot_gate3/md_cases"
    new_dir = paths.results_dir / "f4_f6_full/md_cases"
    rows = []
    for src_tag, d in [("phase4_pilot_5ns", pilot_dir), ("phase5_full_3ns", new_dir)]:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            rec["md_batch"] = src_tag
            rows.append(rec)
    if not rows:
        print("[05c-merge] No MD JSONs found.")
        return
    df = pd.DataFrame(rows).drop_duplicates(subset=["case_id"], keep="last").sort_values(["is_wt", "uniprot_id", "matrix_id", "case_id"], ascending=[False, True, True, True]).reset_index(drop=True)

    wt_df = df[df["is_wt"] == True].set_index(["uniprot_id", "matrix_id"])
    for col, dcol in [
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
            k = (r["uniprot_id"], r["matrix_id"])
            if k in wt_df.index and pd.notna(r[col]) and pd.notna(wt_df.loc[k, col]):
                vals.append(round(float(r[col]) - float(wt_df.loc[k, col]), 4))
            else:
                vals.append(float("nan"))
        df[dcol] = vals

    out_dir = paths.results_dir / "f4_f6_full"
    df.to_parquet(out_dir / "f5_full_md_metrics.parquet", index=False)
    df.to_csv(out_dir / "f5_full_md_metrics.tsv", sep="\t", index=False)
    print(f"[05c-merge] Merged {len(df)} total explicit-matrix MD runs ({int((df['status']=='OK').sum())} OK) -> {out_dir / 'f5_full_md_metrics.parquet'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice-start", type=int, default=0)
    ap.add_argument("--slice-end", type=int, default=60)
    ap.add_argument("--prod-ns", type=float, default=3.0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    paths = resolve_paths()
    if args.merge_only:
        merge_full_md(paths)
        return

    # Direct compact trajectory & QM snapshot archives into separate f5_full subdirs so Pilot archive stays untouched!
    class _F5Paths:
        def __init__(self, base):
            self._base = base
            self.md_dir = base.md_dir
            self.xtb_dir = base.xtb_dir / "f5_full"
            self.results_dir = base.results_dir
            self.xtb_dir.mkdir(parents=True, exist_ok=True)
    f5_paths = _F5Paths(paths)

    cases = build_new_md_cases(paths)
    sel = cases[args.slice_start:args.slice_end]
    out_dir = paths.results_dir / "f4_f6_full/md_cases"
    out_dir.mkdir(parents=True, exist_ok=True)

    job_tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    scratch_root = Path(f"/tmp/feab_f5md_{job_tag}")
    scratch_root.mkdir(parents=True, exist_ok=True)

    print(f"[05c-md] Running slice [{args.slice_start}:{args.slice_end}] ({len(sel)} / {len(cases)} new cases) | prod_ns={args.prod_ns}", flush=True)
    try:
        for idx, case in enumerate(sel, start=1):
            cid = case["case_id"]
            out_j = out_dir / f"{cid}.json"
            if out_j.is_file() and not args.overwrite:
                prev = json.loads(out_j.read_text(encoding="utf-8"))
                if prev.get("status") == "OK" and float(prev.get("prod_ns", 0.0)) >= args.prod_ns - 1e-3:
                    print(f"  [{idx}/{len(sel)}] SKIP {cid} (already OK)", flush=True)
                    continue
            print(f"  [{idx}/{len(sel)}] START {cid} ({case['uniprot_id']} {case['mature_mutation_str']} | {case['matrix_id']} pH={case['pH']} T={case['temp_K']}K)", flush=True)
            res = m04c.run_one_case(case, f5_paths, scratch_root, prod_ns=args.prod_ns, use_hmr=True)
            out_j.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(
                f"  [{idx}/{len(sel)}] DONE {cid} | wall={res['wall_sec']}s (prod={res['md_prod_sec']}s) | "
                f"RMSD={res['core_backbone_rmsd_A']}A | NAC55={res['nac_frac_55']} | LacInt={res['lactate_intrusion_rate']} | "
                f"GBSA={res['gbsa_dG_bind_kcal']} | SS={res['n_disulfides']}",
                flush=True,
            )
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)
    merge_full_md(paths)


if __name__ == "__main__":
    main()
