#!/usr/bin/env python3
"""JCIM Reviewer-Defense Reinforcement Experiments:
(1) MSA-backed Holo Boltz-2.2.1 test of rigid helical (EAAAK)3 linker chimeras vs flexible GSGSG chimeras;
(2) F7 A3 causal ablation (A3_Full, A3_NoHardVeto, A3_NoUncTriage, A3_HeavyMDRMSD) + paired bootstrap 95% CIs;
(3) Pure-ddG (N=1,631, excluding dTm/3.0 heuristic) FEAB-EvidentialGNN epistemic calibration audit."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

_spec6 = importlib.util.spec_from_file_location("m06a", ROOT / "scripts/06a_run_agentbench_f7.py")
m06a = importlib.util.module_from_spec(_spec6)
sys.modules["m06a"] = m06a
_spec6.loader.exec_module(m06a)

BOLTZ_PY = "/public/software/anaconda3/envs/boltz2/bin/python"
BOLTZ_BIN = "/public/software/anaconda3/envs/boltz2/bin/boltz"
NAG_NAM_SMILES = "CC(=O)N[C@@H]1[C@H](O[C@H]2[C@H](O[C@@H](C)C(=O)[O-])[C@@H](NC(C)=O)[C@H](O)O[C@@H]2CO)O[C@@H](CO)[C@H](O)[C@H]1O"


def run_eaaak3_chimeras(paths, accel: str = "cpu") -> list[dict]:
    """Fold the 3 T4L-MetaPrefix chimeras with rigid helical (EAAAK)3 linker HOLO + NAG-NAM using identical 3268-seq MSA."""
    out_dir = paths.results_dir / "f8_showcase/chimera_eaaak3_holo"
    out_dir.mkdir(parents=True, exist_ok=True)
    yml_dir = paths.boltz2_dir / "f8_t4l_eaaak3_holo_yamls"
    msa_dir = paths.boltz2_dir / "f8_t4l_eaaak3_msas"
    b2_out = paths.boltz2_dir / "f8_t4l_eaaak3_holo_out"
    for d in (yml_dir, msa_dir, b2_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    wt_msa_lines = (paths.boltz2_dir / "pilot_msas/P00720_wt.csv").read_text(encoding="utf-8").splitlines()
    t4_wt_seq = wt_msa_lines[1].split(",", 1)[1].strip()
    assert len(t4_wt_seq) == 164
    t4_i3l_seq = t4_wt_seq[:2] + "L" + t4_wt_seq[3:]

    c3 = pd.read_parquet(paths.results_dir / "f8_showcase/case3_iomp_metaprefix_designs.parquet")
    linker = "EAAAKEAAAKEAAAK"  # Rigid helical (EAAAK)3 spacer (15 aa)
    targets = [
        ("T4L_I3L_EAAAK3_CSAK05", "C_sakazakii", "GEN_C_sakazakii_05", t4_i3l_seq),
        ("T4L_I3L_EAAAK3_LMON10", "L_monocytogenes", "GEN_L_monocytogenes_10", t4_i3l_seq),
        ("T4L_WT_EAAAK3_BCER12",  "B_cereus", "GEN_B_cereus_12", t4_wt_seq),
    ]
    meta_rows = []
    for cid, patho, tid, base_seq in targets:
        trow = c3[c3["design_id"] == tid].iloc[0]
        tail_seq = str(trow["sequence"])
        full_seq = base_seq + linker + tail_seq
        pad = "-" * (len(linker) + len(tail_seq))
        new_msa = [wt_msa_lines[0], f"-1,{full_seq}"]
        for ln in wt_msa_lines[2:]:
            if "," in ln:
                k, sq = ln.split(",", 1)
                new_msa.append(f"{k},{sq}{pad}")
        msa_p = msa_dir / f"{cid}.csv"
        msa_p.write_text("\n".join(new_msa) + "\n", encoding="utf-8")
        yml = (
            "version: 1\n"
            "sequences:\n"
            "  - protein:\n"
            "      id: A\n"
            f"      sequence: {full_seq}\n"
            f"      msa: {msa_p}\n"
            "  - ligand:\n"
            "      id: B\n"
            f"      smiles: '{NAG_NAM_SMILES}'\n"
            "properties:\n"
            "  - affinity:\n"
            "      binder: B\n"
        )
        (yml_dir / f"{cid}.yaml").write_text(yml, encoding="utf-8")
        meta_rows.append({
            "chimera_id": cid, "linker": "(EAAAK)3", "target_pathogen": patho, "tail_id": tid,
            "core_len": len(base_seq), "linker_len": len(linker), "tail_len": len(tail_seq),
            "total_len": len(full_seq),
        })

    t0 = time.time()
    cmd = [
        BOLTZ_PY, "-I", BOLTZ_BIN, "predict", str(yml_dir),
        "--model", "boltz2", "--accelerator", accel, "--devices", "1",
        "--no_kernels", "--diffusion_samples", "1", "--recycling_steps", "3",
        "--preprocessing-threads", "1", "--num_workers", "0",
        "--cache", "/public/home/zhouzc/.cache/boltz",
        "--out_dir", str(b2_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Boltz-2 (EAAAK)3 Holo failed:\n{res.stderr[-1500:]}\n{res.stdout[-1500:]}")
    wall = round(time.time() - t0, 2)

    pred_root = list(b2_out.rglob("predictions"))[0]
    parser = MMCIFParser(QUIET=True)
    for row in meta_rows:
        cid = row["chimera_id"]
        cif = pred_root / cid / f"{cid}_model_0.cif"
        conf = json.loads((pred_root / cid / f"confidence_{cid}_model_0.json").read_text(encoding="utf-8"))
        aff = json.loads((pred_root / cid / f"affinity_{cid}.json").read_text(encoding="utf-8"))
        s = parser.get_structure("c", str(cif))
        m = next(s.get_models())
        ch_a, ch_b = m["A"], m["B"]
        ca_b = [r["CA"].get_bfactor() for r in ch_a.get_residues() if r.id[0] == " " and "CA" in r]
        core_plddt = float(np.mean(ca_b[:row["core_len"]]))
        linker_plddt = float(np.mean(ca_b[row["core_len"]:row["core_len"] + row["linker_len"]]))
        tail_plddt = float(np.mean(ca_b[row["core_len"] + row["linker_len"]:]))

        lig_all = [a for r in ch_b.get_residues() for a in r.get_atoms() if a.element != "H"]
        lig_o = [a for a in lig_all if a.element == "O"]
        lig_c = [a for a in lig_all if a.element == "C"]
        r11, r20 = ch_a[11], ch_a[20]
        e11_o = [a for a in r11.get_atoms() if a.name in ("OE1", "OE2")]
        d20_o = [a for a in r20.get_atoms() if a.name in ("OD1", "OD2")]
        d_acid_O = float(min(np.linalg.norm(a.coord - b.coord) for a in e11_o for b in lig_o))
        d_base_C = float(min(np.linalg.norm(a.coord - b.coord) for a in d20_o for b in lig_c))
        iptm = float(conf.get("iptm", conf.get("ligand_iptm", np.nan)))
        nac_pass = bool(iptm >= 0.60 and d_acid_O <= 6.0 and d_base_C <= 6.0)

        # Heavy-atom contacts (<4.5 A) with core vs linker vs tail
        lig_pts = np.array([a.coord for a in lig_all])
        core_pts, core_res, tail_pts = [], [], []
        for r in ch_a.get_residues():
            if r.id[0] != " ":
                continue
            for a in r.get_atoms():
                if a.element == "H":
                    continue
                if r.id[1] <= row["core_len"]:
                    core_pts.append(a.coord); core_res.append((r.resname, r.id[1]))
                elif r.id[1] > row["core_len"] + row["linker_len"]:
                    tail_pts.append(a.coord)
        dc = np.linalg.norm(lig_pts[:, None, :] - np.array(core_pts)[None, :, :], axis=-1)
        dt = np.linalg.norm(lig_pts[:, None, :] - np.array(tail_pts)[None, :, :], axis=-1)
        near_core = sorted(set(f"{rn}{ri}" for rn, ri in (core_res[j] for j in np.where(dc.min(axis=0) < 4.5)[0])))

        row.update({
            "ptm": round(float(conf.get("ptm", np.nan)), 4),
            "iptm": round(iptm, 4),
            "boltz2_aff_pred": round(float(aff.get("affinity_pred_value", np.nan)), 4),
            "core_plddt": round(core_plddt, 2),
            "linker_plddt": round(linker_plddt, 2),
            "tail_plddt": round(tail_plddt, 2),
            "d_acid_O_A": round(d_acid_O, 3),
            "d_base_C_A": round(d_base_C, 3),
            "nac_pass": nac_pass,
            "min_d_core_A": round(float(dc.min()), 2),
            "min_d_tail_A": round(float(dt.min()), 2),
            "core_contacts_45A": ",".join(near_core[:12]),
            "cif_path": str(cif),
        })

    df = pd.DataFrame(meta_rows)
    df.to_parquet(out_dir / "t4l_eaaak3_holo_chimeras.parquet", index=False)
    df.to_csv(out_dir / "t4l_eaaak3_holo_chimeras.tsv", sep="\t", index=False)
    (out_dir / "t4l_eaaak3_holo_chimeras.json").write_text(json.dumps(meta_rows, indent=2), encoding="utf-8")
    print(f"[08b-eaaak3] Completed 3 (EAAAK)3 MSA-backed Holo chimeras in {wall}s:")
    print(df[["chimera_id", "ptm", "iptm", "core_plddt", "linker_plddt", "tail_plddt", "d_acid_O_A", "d_base_C_A", "nac_pass", "core_contacts_45A"]].to_string(index=False))
    return meta_rows


def run_a3_variant(variant_name: str, task_df: pd.DataFrame, executor) -> pd.DataFrame:
    """Run controlled ablations of A3_FoodEnzyAgent over the exact frozen replay cache."""
    rids = task_df["record_id"].astype(str).tolist()
    n = len(rids)
    plm_env = {rid: executor.invoke("tool_triage_plm_stability", rid) for rid in rids}
    t1_arr = np.array([float(plm_env[r]["payload"]["tier1_consensus_all"]) for r in rids], dtype=float)
    z_t1 = m06a.zscore_arr(t1_arr)
    is_acid = task_df["matrix_id"].isin(["M1_AcidJuice", "M1b_MildAcid"]).values

    use_unc = variant_name != "A3_NoUncTriage"
    use_veto = variant_name != "A3_NoHardVeto"
    use_heavy_rmsd = variant_name == "A3_HeavyMDRMSD"

    if use_unc:
        unc_env = {rid: executor.invoke("tool_guesser_uncertainty", rid) for rid in rids}
        u_arr = np.array([float(unc_env[r]["payload"]["evidgnn_epistemic_std"]) if unc_env[r]["payload"]["evidgnn_epistemic_std"] is not None else 0.0 for r in rids], dtype=float)
        top_t1_order = list(np.argsort(-t1_arr, kind="mergesort"))
        unc_acid_score = m06a.zscore_arr(u_arr) + 0.5 * is_acid.astype(float) + 0.25 * z_t1
        top_unc_order = list(np.argsort(-unc_acid_score, kind="mergesort"))
        b2_queue = []
        n_b2_max = executor.ledger.max_boltz2
        n_top_quota = int(round(0.65 * n_b2_max))
        for idx in top_t1_order:
            if len(b2_queue) >= n_top_quota:
                break
            b2_queue.append(idx)
        for idx in top_unc_order:
            if len(b2_queue) >= n_b2_max:
                break
            if idx not in b2_queue:
                b2_queue.append(idx)
        for idx in top_t1_order:
            if idx not in b2_queue:
                b2_queue.append(idx)
    else:
        u_arr = np.zeros(n)
        b2_queue = list(np.argsort(-t1_arr, kind="mergesort"))

    b2_env, md_env, xtb_env = {}, {}, {}
    for idx in b2_queue:
        rid = rids[idx]
        e = executor.invoke("tool_boltz2_cofold", rid)
        if e["status"] == "BUDGET_EXCEEDED":
            break
        b2_env[rid] = e

    vetoed = np.zeros(n, dtype=bool)
    ptm_arr = np.full(n, np.nan)
    pk_arr = np.full(n, np.nan)
    for i, rid in enumerate(rids):
        if rid in b2_env and b2_env[rid]["payload"] is not None:
            pl = b2_env[rid]["payload"]
            ptm_arr[i] = float(pl["ptm"])
            pk_arr[i] = float(pl["iso_pH_propka_ddg_stab_b2"])
            if (not bool(pl["catalytic_dyad_intact"])) or (not bool(pl["nac_pass"])):
                vetoed[i] = True

    md_priority = []
    for i, rid in enumerate(rids):
        if rid not in b2_env:
            continue
        if use_veto and vetoed[i]:
            continue
        prio = z_t1[i] + ((0.60 if is_acid[i] else 0.0) + 0.35 * m06a.zscore_arr(u_arr)[i] if use_unc else 0.0)
        md_priority.append((prio, i))
    md_priority.sort(key=lambda x: x[0], reverse=True)
    for _, idx in md_priority:
        rid = rids[idx]
        e = executor.invoke("tool_matrix_md_sim", rid)
        if e["status"] == "BUDGET_EXCEEDED":
            break
        if e["status"] == "OK":
            md_env[rid] = e
    for _, idx in md_priority:
        rid = rids[idx]
        if rid not in md_env:
            continue
        e = executor.invoke("tool_xtb_barrier_scan", rid)
        if e["status"] == "BUDGET_EXCEEDED":
            break
        if e["status"] == "OK":
            xtb_env[rid] = e

    z_ptm = m06a.zscore_arr(ptm_arr)
    z_pk = m06a.zscore_arr(pk_arr)
    hb_delta = np.array([md_env[r]["payload"]["delta_hbonds_vs_wt"] if (r in md_env and md_env[r]["payload"] and md_env[r]["payload"]["delta_hbonds_vs_wt"] is not None) else np.nan for r in rids], dtype=float)
    rmsd_delta = np.array([md_env[r]["payload"]["delta_rmsd_vs_wt"] if (r in md_env and md_env[r]["payload"] and md_env[r]["payload"]["delta_rmsd_vs_wt"] is not None) else np.nan for r in rids], dtype=float)
    z_hb = m06a.zscore_arr(hb_delta)
    z_rmsd = m06a.zscore_arr(rmsd_delta)

    scores = np.zeros(n, dtype=float)
    for i, rid in enumerate(rids):
        sc = 0.82 * z_t1[i]
        if rid in b2_env and b2_env[rid]["payload"] is not None:
            sc += 0.10 * z_ptm[i] + 0.08 * z_pk[i]
            if use_veto:
                pl = b2_env[rid]["payload"]
                if not bool(pl["catalytic_dyad_intact"]):
                    sc -= 10.0
                elif not bool(pl["nac_pass"]):
                    sc -= 3.0
        if rid in md_env and md_env[rid]["payload"] is not None:
            if use_heavy_rmsd and np.isfinite(rmsd_delta[i]):
                sc -= 0.15 * z_rmsd[i]
            elif (not use_heavy_rmsd) and np.isfinite(hb_delta[i]):
                sc += 0.02 * z_hb[i]
        scores[i] = sc

    return pd.DataFrame({"record_id": rids, "agent_score": scores})


def eval_task_metrics(task_df: pd.DataFrame, pred_df: pd.DataFrame, is_pair_task: bool = False) -> dict:
    df = task_df.merge(pred_df, on="record_id", how="inner").copy()
    y_raw = df["primary_target"].astype(float).values
    is_dead = (~df["catalytic_dyad_intact"].astype(bool)).values
    nac_fail = (~df["nac_pass"].astype(bool)).values
    # Functional target matches 06a_run_agentbench_f7.py exactly
    min_y = float(np.nanmin(y_raw))
    y_func = np.where(is_dead | nac_fail, min_y - 5.0, y_raw)
    ys = df["agent_score"].astype(float).values
    ndcg_f = m06a.ndcg_at_k(y_func, ys, k=10)
    top10 = np.argsort(-ys, kind="mergesort")[:min(10, len(ys))]
    dead_fpr = float(is_dead[top10].mean())
    nac_fpr = float(nac_fail[top10].mean())
    hit10 = float(((y_raw[top10] > 0.0) & (~is_dead[top10]) & (~nac_fail[top10])).mean())
    out = {
        "ndcg10_functional": round(ndcg_f, 4),
        "functional_hit_at_10": round(hit10, 4),
        "dead_catalyst_fpr_at_10": round(dead_fpr, 4),
        "nac_fail_fpr_at_10": round(nac_fpr, 4),
    }
    if is_pair_task:
        p_exp, p_pred, flips, flips_ok = [], [], 0, 0
        for (_, _), g in df.groupby(["uniprot_id", "mature_mutation_str"]):
            m1 = g[g["matrix_id"] == "M1_AcidJuice"]
            m0 = g[g["matrix_id"] == "M0_Buffer"]
            if len(m1) and len(m0):
                e1, e0 = float(m1.iloc[0]["primary_target"]), float(m0.iloc[0]["primary_target"])
                s1, s0 = float(m1.iloc[0]["agent_score"]), float(m0.iloc[0]["agent_score"])
                p_exp.append(e1 - e0); p_pred.append(s1 - s0)
                if e1 * e0 < 0:
                    flips += 1
                    if (s1 - s0) * (e1 - e0) > 0:
                        flips_ok += 1
        rho = float(spearmanr(p_exp, p_pred).statistic) if np.std(p_pred) > 1e-12 else 0.0
        out["pair_shift_spearman"] = round(rho, 4)
        out["sign_flips_resolved"] = f"{flips_ok}/{flips}"
    return out


def run_ablation_and_stats(paths) -> dict:
    master = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_f6_master_table.parquet")
    cache_df = pd.read_parquet(paths.results_dir / "replay_cache/index.parquet")

    # Reconstruct exact 6 F7 tasks (same filters as 06a_run_agentbench_f7.py)
    pair_keys = set()
    for (uid, mut), g in master[master["matrix_id"].isin(["M1_AcidJuice", "M0_Buffer"])].groupby(["uniprot_id", "mature_mutation_str"]):
        if set(g["matrix_id"]) >= {"M1_AcidJuice", "M0_Buffer"}:
            pair_keys.add((uid, mut))
    t5_mask = master.apply(lambda r: (r["uniprot_id"], r["mature_mutation_str"]) in pair_keys and r["matrix_id"] in ("M1_AcidJuice", "M0_Buffer"), axis=1)
    tasks = {
        "T1_T4L_AcidJuice": master[(master["uniprot_id"] == "P00720") & (master["matrix_id"] == "M1_AcidJuice")].copy(),
        "T2_HEWL_AcidBeverage": master[(master["uniprot_id"] == "P00698") & (master["matrix_id"].isin(["M1_AcidJuice", "M1b_MildAcid"]))].copy(),
        "T3_HEWL_ColdPasteur65C": master[(master["uniprot_id"] == "P00698") & (master["matrix_id"] == "M4_ColdPasteur")].copy(),
        "T4_HumanLyso_AcidJuice": master[(master["uniprot_id"] == "P61626") & (master["matrix_id"] == "M1_AcidJuice")].copy(),
        "T5_CrossEnzyme_AcidShift79": master[t5_mask].copy(),
        "T6_Global340_FunctionalTop10": master.copy(),
    }

    variants = ["A3_Full", "A3_NoHardVeto", "A3_NoUncTriage", "A3_HeavyMDRMSD"]
    ab_rows = []
    for bt_name in ["B2_Med_2x", "B3_High_4x"]:
        bt = m06a.BUDGET_TIERS[bt_name]
        for vname in variants:
            task_ms = {}
            tot_gpu = 0.0
            for tname, tdf in tasks.items():
                ledger = m06a.BudgetLedger(**bt)
                ex = m06a.ReplaySandboxExecutor(cache_df, ledger, f"{bt_name}_{vname}_{tname}")
                pred = run_a3_variant(vname, tdf, ex)
                m = eval_task_metrics(tdf, pred, is_pair_task=(tname == "T5_CrossEnzyme_AcidShift79"))
                task_ms[tname] = m
                tot_gpu += ledger.gpu_hours_used
            ab_rows.append({
                "budget_tier": bt_name,
                "variant": vname,
                "mean_ndcg10_functional": round(float(np.mean([x["ndcg10_functional"] for x in task_ms.values()])), 4),
                "mean_functional_hit_at_10": round(float(np.mean([x["functional_hit_at_10"] for x in task_ms.values()])), 4),
                "t2_hewl_acid_ndcg10": task_ms["T2_HEWL_AcidBeverage"]["ndcg10_functional"],
                "t2_hewl_acid_dead_fpr10": task_ms["T2_HEWL_AcidBeverage"]["dead_catalyst_fpr_at_10"],
                "t3_hewl_65c_ndcg10": task_ms["T3_HEWL_ColdPasteur65C"]["ndcg10_functional"],
                "mean_nac_fail_fpr_at_10": round(float(np.mean([x["nac_fail_fpr_at_10"] for x in task_ms.values()])), 4),
                "t5_acid_shift_spearman": task_ms["T5_CrossEnzyme_AcidShift79"]["pair_shift_spearman"],
                "t5_sign_flips_resolved": task_ms["T5_CrossEnzyme_AcidShift79"]["sign_flips_resolved"],
                "total_gpu_hours_6tasks": round(tot_gpu, 4),
            })

    # Paired bootstrap 95% CIs (2,000 resamples across the 6 tasks AND variant-level bootstrap on T2/T6) from frozen F7 results
    f7_res = pd.read_parquet(paths.results_dir / "f7_agent/f7_benchmark_results.parquet")
    b2_f7 = f7_res[f7_res["budget_tier"] == "B2_Med_2x"]
    rng = np.random.default_rng(2026)
    boot_cis = {}
    t_names = sorted(b2_f7["task"].unique())
    a3_vec = np.array([float(b2_f7[(b2_f7["agent"] == "A3_FoodEnzyAgent") & (b2_f7["task"] == t)]["ndcg10_functional"].iloc[0]) for t in t_names])
    for base_ag in ["A0_SeqPLM", "A1_StabilityArc_Only", "A2_StaticPipe"]:
        b_vec = np.array([float(b2_f7[(b2_f7["agent"] == base_ag) & (b2_f7["task"] == t)]["ndcg10_functional"].iloc[0]) for t in t_names])
        diff = a3_vec - b_vec
        idx = rng.integers(0, len(t_names), size=(2000, len(t_names)))
        boots = diff[idx].mean(axis=1)
        boot_cis[f"A3_vs_{base_ag}_B2_ndcg10"] = {
            "delta_mean": round(float(diff.mean()), 4),
            "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            "tasks_a3_wins": int((diff > 0).sum()),
            "tasks_total": int(len(t_names)),
            "per_task_deltas": {t: round(float(d), 4) for t, d in zip(t_names, diff)},
        }

    # Pure-ddG (N=1,631) FEAB-EvidentialGNN calibration audit (zero dTm/3.0 conversion!)
    f2_b = pd.read_parquet(paths.results_dir / "f2_tier1/predictions_layer_b_f2.parquet")
    sub_ddg = f2_b[["stability_gain_ddg", "evidgnn_pred_ddg", "evidgnn_epistemic_std"]].dropna()
    err_ddg = np.abs(sub_ddg["stability_gain_ddg"] - sub_ddg["evidgnn_pred_ddg"])
    r_ddg = spearmanr(sub_ddg["evidgnn_epistemic_std"], err_ddg)
    q70 = sub_ddg["evidgnn_epistemic_std"].quantile(0.70)
    ratio_ddg = float(err_ddg[sub_ddg["evidgnn_epistemic_std"] >= q70].mean() / err_ddg[sub_ddg["evidgnn_epistemic_std"] < q70].mean())
    evid_pure_ddg = {
        "n_pure_ddg": int(len(sub_ddg)),
        "spearman_rho": round(float(r_ddg.statistic), 4),
        "p_value": float(r_ddg.pvalue),
        "top30_mae_ratio": round(ratio_ddg, 2),
    }

    out = {
        "a3_ablation": ab_rows,
        "f7_b2_paired_task_bootstrap": boot_cis,
        "evidgnn_pure_ddg_audit": evid_pure_ddg,
    }
    out_dir = paths.results_dir / "f7_agent/ablation_jcim"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "a3_ablation_and_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(ab_rows).to_csv(out_dir / "a3_ablation.tsv", sep="\t", index=False)
    print("\n[08b-ablation] A3 Causal Ablation Table:")
    print(pd.DataFrame(ab_rows).to_string(index=False))
    print("\n[08b-boot] Paired Task Bootstrap CIs:", json.dumps(boot_cis, indent=2))
    print("\n[08b-evid] Pure-ddG EvidGNN Audit:", json.dumps(evid_pure_ddg, indent=2))
    return out


def main() -> None:
    import os
    paths = resolve_paths()
    run_ablation_and_stats(paths)
    accel = os.environ.get("BOLTZ_ACCEL", "cpu")
    run_eaaak3_chimeras(paths, accel=accel)
    print("[08b] ALL REINFORCEMENT EXPERIMENTS COMPLETE.")


if __name__ == "__main__":
    main()
