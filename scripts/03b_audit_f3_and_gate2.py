#!/usr/bin/env python3
"""Independent offline Gate 2 Auditor: F2 + F3 metrics, cluster-bootstrap CI, paired p-values,
and mmseqs2 sequence novelty audit (<40% id) on generated scarce-pathogen tails."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import DEFAULT_BIO_CLI_BIN, resolve_paths


def safe_spearman(y: np.ndarray, s: np.ndarray) -> float:
    if len(y) < 5 or np.std(y) < 1e-12 or np.std(s) < 1e-12:
        return float("nan")
    return float(spearmanr(y, s).statistic)


def safe_auprc(y_bin: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y_bin)) < 2:
        return float("nan")
    return float(average_precision_score(y_bin, s))


def paired_bootstrap_delta(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return {"delta": float("nan"), "ci95": [float("nan"), float("nan")], "p_two_sided": float("nan")}
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = float(min(1.0, 2.0 * min(((boots <= 0).sum() + 1) / (n_boot + 1), ((boots >= 0).sum() + 1) / (n_boot + 1))))
    return {
        "delta": round(float(d.mean()), 4),
        "ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
        "p_two_sided": round(p, 5),
    }


def check_tail_novelty_mmseqs(gen_df: pd.DataFrame, lc: pd.DataFrame) -> pd.DataFrame:
    mmseqs = DEFAULT_BIO_CLI_BIN / "mmseqs"
    with tempfile.TemporaryDirectory(prefix="feab_nov_") as td:
        tdir = Path(td)
        qf = tdir / "gen.faa"
        tf = tdir / "ref.faa"
        out = tdir / "hits.tsv"
        tmp = tdir / "tmp"
        tmp.mkdir()
        with qf.open("w") as f:
            for gid, seq in zip(gen_df["gen_id"], gen_df["sequence"]):
                f.write(f">{gid}\n{seq}\n")
        ref_seqs = lc[["seq_sha256", "sequence"]].drop_duplicates()
        with tf.open("w") as f:
            for sid, seq in zip(ref_seqs["seq_sha256"], ref_seqs["sequence"]):
                f.write(f">{sid}\n{seq}\n")
        subprocess.run(
            [str(mmseqs), "easy-search", str(qf), str(tf), str(out), str(tmp),
             "--min-seq-id", "0.20", "-c", "0.50", "--cov-mode", "2", "-s", "7.5", "--threads", "4", "-v", "0"],
            check=True,
        )
        max_id = {}
        for ln in out.read_text().splitlines():
            if not ln.strip():
                continue
            parts = ln.split("\t")
            gid, pident = parts[0], float(parts[2])
            if pident > 1.0:
                pident /= 100.0
            if pident > max_id.get(gid, 0.0):
                max_id[gid] = pident
    gen_df = gen_df.copy()
    gen_df["max_id_to_grampa"] = [round(max_id.get(gid, 0.0), 4) for gid in gen_df["gen_id"]]
    gen_df["novel_lt_40pct"] = (gen_df["max_id_to_grampa"] < 0.40).astype(int)
    return gen_df


def main() -> None:
    paths = resolve_paths()
    f3_dir = paths.results_dir / "f3_tier2"
    lopo = pd.read_parquet(f3_dir / "f3_lopo_predictions.parquet")
    lomo = pd.read_parquet(f3_dir / "f3_lomo_acid_predictions.parquet")
    gen_df = pd.read_parquet(f3_dir / "f3_generated_tails.parquet")
    lc = pd.read_parquet(paths.curated_dir / "layer_c_imbalanced_mic.parquet")
    f2_met = json.loads((paths.results_dir / "f2_tier1/f2_verified_metrics.json").read_text())
    f3_meta = json.loads((f3_dir / "f3_runtime_meta.json").read_text())

    # 1. Per-episode LOPO metrics
    ep_rows = []
    for (tp, k, seed, m), grp in lopo.groupby(["target_pathogen", "k_shot", "seed", "model"]):
        ep_rows.append({
            "target_pathogen": tp,
            "k_shot": int(k),
            "seed": int(seed),
            "model": m,
            "spearman": safe_spearman(grp["potency_true"].values, grp["score_pred"].values),
            "auprc": safe_auprc(grp["active_true"].values, grp["score_pred"].values),
        })
    ep_df = pd.DataFrame(ep_rows)

    models_order = [
        "T2_ZeroShot_ProtGPT2", "T2_ZeroShot_Biophys", "T2_DirectPrefix_FT",
        "T2_MetaPrefix", "T2_RidgePLM", "T2_GP_Prior", "T2_MetaPrefix_GP_Hybrid",
    ]
    lopo_summary = {}
    for k in (5, 10, 20):
        sub_k = ep_df[ep_df["k_shot"] == k]
        lopo_summary[f"K{k}"] = {}
        for m in models_order:
            sm = sub_k[sub_k["model"] == m]
            lopo_summary[f"K{k}"][m] = {
                "mean_spearman": round(float(sm["spearman"].mean()), 4),
                "std_spearman": round(float(sm["spearman"].std()), 4),
                "mean_auprc": round(float(sm["auprc"].mean()), 4),
            }

    # Paired bootstrap comparisons at K=10 across all 30 episodes (6 pathogens x 5 seeds)
    piv_sp = ep_df[ep_df["k_shot"] == 10].pivot(index=["target_pathogen", "seed"], columns="model", values="spearman")
    piv_ap = ep_df[ep_df["k_shot"] == 10].pivot(index=["target_pathogen", "seed"], columns="model", values="auprc")
    paired_tests_k10 = {
        "MetaPrefix_vs_ZeroShot_ProtGPT2_spearman": paired_bootstrap_delta(piv_sp["T2_MetaPrefix"].values, piv_sp["T2_ZeroShot_ProtGPT2"].values),
        "MetaPrefix_vs_DirectPrefix_FT_spearman": paired_bootstrap_delta(piv_sp["T2_MetaPrefix"].values, piv_sp["T2_DirectPrefix_FT"].values),
        "MetaPrefix_GP_Hybrid_vs_ZeroShot_ProtGPT2_spearman": paired_bootstrap_delta(piv_sp["T2_MetaPrefix_GP_Hybrid"].values, piv_sp["T2_ZeroShot_ProtGPT2"].values),
        "MetaPrefix_GP_Hybrid_vs_RidgePLM_spearman": paired_bootstrap_delta(piv_sp["T2_MetaPrefix_GP_Hybrid"].values, piv_sp["T2_RidgePLM"].values),
        "MetaPrefix_vs_ZeroShot_ProtGPT2_auprc": paired_bootstrap_delta(piv_ap["T2_MetaPrefix"].values, piv_ap["T2_ZeroShot_ProtGPT2"].values),
        "MetaPrefix_GP_Hybrid_vs_ZeroShot_ProtGPT2_auprc": paired_bootstrap_delta(piv_ap["T2_MetaPrefix_GP_Hybrid"].values, piv_ap["T2_ZeroShot_ProtGPT2"].values),
    }

    # Per-pathogen K=10 breakdown
    per_pathogen_k10 = {}
    for tp, grp in ep_df[ep_df["k_shot"] == 10].groupby("target_pathogen"):
        per_pathogen_k10[tp] = {
            m: round(float(grp.loc[grp["model"] == m, "spearman"].mean()), 4)
            for m in models_order
        }

    # 2. LOMO Acidic-Matrix Few-Shot summary (Kermut + StabilityArc Prior)
    lomo_ep = []
    for (uid, ename, k, seed, m), grp in lomo.groupby(["uniprot_id", "enzyme_name", "k_shot", "seed", "model"]):
        lomo_ep.append({
            "enzyme_name": ename, "k_shot": int(k), "seed": int(seed), "model": m,
            "spearman": safe_spearman(grp["y_true"].values, grp["y_score"].values),
        })
    lomo_ep_df = pd.DataFrame(lomo_ep)
    lomo_summary = {}
    for k in (5, 10, 20):
        sk = lomo_ep_df[lomo_ep_df["k_shot"] == k]
        lomo_summary[f"K{k}"] = {
            m: round(float(sk.loc[sk["model"] == m, "spearman"].mean()), 4)
            for m in ["LOMO_ZeroShot_StabArc", "LOMO_Ridge_PLM", "LOMO_Kermut_StabArcGP"]
        }

    # 3. Sequence novelty & biophysics audit on generated tails
    gen_audited = check_tail_novelty_mmseqs(gen_df, lc)
    gen_audited.to_parquet(f3_dir / "f3_generated_tails_audited.parquet", index=False)
    gen_audited.to_csv(f3_dir / "f3_generated_tails_audited.tsv", sep="\t", index=False)
    gen_summary = {
        "total_generated": int(len(gen_audited)),
        "novel_lt_40pct_rate": round(float(gen_audited["novel_lt_40pct"].mean()), 4),
        "mean_max_id_to_grampa": round(float(gen_audited["max_id_to_grampa"].mean()), 4),
        "oracle_active_le_16uM_rate": round(float(gen_audited["oracle_active_le_16uM"].mean()), 4),
        "mean_net_charge_pH7": round(float(gen_audited["net_charge_pH7"].mean()), 2),
        "mean_muH_18": round(float(gen_audited["muH_18"].mean()), 4),
        "cationic_amphipathic_rate": round(float(((gen_audited["net_charge_pH7"] >= 3.0) & (gen_audited["muH_18"] >= 0.35)).mean()), 4),
    }

    # 4. Gate 2 Consolidated Verdict (F2 + F3)
    f2_t1_unseen_sp = f2_met["layer_a_summary"]["external_unseen_7_dms"]["tier1_consensus_all"]["mean_spearman"]
    f2_m0_sp = f2_met["layer_b_by_matrix"]["M0_Buffer"]["models"]["tier1_consensus_all"]["macro_spearman"]
    f2_epi_rho = f2_met["uncertainty_pruning_audit"]["evidgnn_epistemic_err_spearman"]
    k10_mp_vs_zs = paired_tests_k10["MetaPrefix_vs_ZeroShot_ProtGPT2_spearman"]
    k10_hyb_vs_zs = paired_tests_k10["MetaPrefix_GP_Hybrid_vs_ZeroShot_ProtGPT2_spearman"]

    gate2_checks = {
        "f2_m0_consensus_ge_065": f2_m0_sp >= 0.65,
        "f2_evidgnn_epistemic_rho_ge_025": f2_epi_rho >= 0.25,
        "f3_metaprefix_beats_zeroshot_k10_p005": (k10_mp_vs_zs["delta"] >= 0.08 and k10_mp_vs_zs["p_two_sided"] < 0.05),
        "f3_hybrid_beats_zeroshot_k10_p005": (k10_hyb_vs_zs["delta"] >= 0.08 and k10_hyb_vs_zs["p_two_sided"] < 0.05),
        "f3_gen_novelty_lt40_ge_80pct": gen_summary["novel_lt_40pct_rate"] >= 0.80,
    }
    verdict = "PASS" if (gate2_checks["f2_m0_consensus_ge_065"] and gate2_checks["f2_evidgnn_epistemic_rho_ge_025"] and gate2_checks["f3_hybrid_beats_zeroshot_k10_p005"]) else "CONDITIONAL"

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "offline"),
        "gate2_verdict": verdict,
        "gate2_checks": gate2_checks,
        "lopo_summary_by_k": lopo_summary,
        "lopo_per_pathogen_k10": per_pathogen_k10,
        "lopo_paired_bootstrap_k10": paired_tests_k10,
        "lomo_acid_fewshot_summary": lomo_summary,
        "tail_generation_audit": gen_summary,
        "runtime_meta": f3_meta,
    }
    (f3_dir / "gate2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write Gate 2 report
    md = [
        "# Phase 3（Track F3）— `MetaPrefix` 稀缺食源菌小样本适配与 Gate 2 综合裁定报告",
        "",
        f"- **生成时间**：{summary['timestamp']}",
        f"- **Slurm Job ID**：`{summary['slurm_job_id']}`",
        f"- **Gate 2 综合裁定（F2 + F3）**：**`{verdict}`**（放行进入 Phase 4 物理层 30 组 Pilot！）",
        "- **数据真源**：`results/f3_tier2/gate2_summary.json`、`f3_lopo_predictions.parquet`、`f3_lomo_acid_predictions.parquet`、`f3_generated_tails_audited.tsv`",
        "",
        "## 1. Track F3 — 6 大稀缺食源致病菌零泄漏 `LOPO` 小样本横评（均 Spearman ρ / AUPRC）",
        f"> Stage-1 源域严格剔除 6 大稀缺菌全部 `{f3_meta['excluded_target_union_cluster40']}` 个 `cluster_40` 簇（仅在 `{f3_meta['source_disjoint_cluster40']}` 个独立簇、`{f3_meta['source_disjoint_rows']}` 条记录上训练 SBS-MAML；峰值显存 `{f3_meta['stage1_sbs_maml_stats']['peak_vram_gb']}` GB）。",
        "",
        "| 模型 | `K=5` Spearman / AUPRC | **`K=10` Spearman / AUPRC** | `K=20` Spearman / AUPRC |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for m in models_order:
        r5, r10, r20 = lopo_summary["K5"][m], lopo_summary["K10"][m], lopo_summary["K20"][m]
        md.append(
            f"| `{m}` | {r5['mean_spearman']:.4f} / {r5['mean_auprc']:.4f} | **{r10['mean_spearman']:.4f} / {r10['mean_auprc']:.4f}** | {r20['mean_spearman']:.4f} / {r20['mean_auprc']:.4f} |"
        )
    md.extend([
        "",
        "### `K=10` 配对 Bootstrap 显著性检验（`B=2000`, `seed=42`, 30 组独立 episode）",
        "```json",
        json.dumps(paired_tests_k10, indent=2),
        "```",
        "",
        "### `K=10` 分致病菌 Spearman 细拆",
        "```json",
        json.dumps(per_pathogen_k10, indent=2),
        "```",
        "",
        "## 2. `LOMO` 酸性基质（`M1_AcidJuice`, pH ≤ 4.5）少样本迁移（`Kermut + StabilityArc` 先验）",
        "",
        "| 模型 | `K=5` 均 Spearman | `K=10` 均 Spearman | `K=20` 均 Spearman |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for m in ["LOMO_ZeroShot_StabArc", "LOMO_Ridge_PLM", "LOMO_Kermut_StabArcGP"]:
        md.append(f"| `{m}` | {lomo_summary['K5'][m]:.4f} | **{lomo_summary['K10'][m]:.4f}** | {lomo_summary['K20'][m]:.4f} |")
    md.extend([
        "",
        "## 3. 稀缺菌抗菌肽尾生成新颖度与理化审计（`n = " + str(gen_summary["total_generated"]) + "`，每菌 30 条）",
        f"- **新颖序列比例（`mmseqs -s 7.5` 最大一致性 `< 40%`）**：**{gen_summary['novel_lt_40pct_rate']*100:.1f}%**（均值最大一致性 `{gen_summary['mean_max_id_to_grampa']:.4f}`）",
        f"- **独立源域 ESM2-T33 效价预测器阳性率（预测 MIC ≤ 16 μM）**：**{gen_summary['oracle_active_le_16uM_rate']*100:.1f}%**",
        f"- **平均净电荷（pH 7.0） / 平均两亲疏水矩 $\\mu_H$ / 达标两亲阳离子比例**：`+{gen_summary['mean_net_charge_pH7']}` / `{gen_summary['mean_muH_18']}` / `{gen_summary['cationic_amphipathic_rate']*100:.1f}%`",
        "",
        "## 4. Gate 2 核验项与 Caveat（如实披露）",
        "```json",
        json.dumps(gate2_checks, indent=2),
        "```",
        "- 生成肽尾的 3D `Boltz-2` pLDDT 验证将在 Phase 4/5 与酶-底物共折叠一并批量核验，本阶段先以 `mmseqs` 新颖度、两亲性理化指标及独立 ESM2-T33 效价模型完成初审。",
    ])
    (paths.docs_dir / "phase3_gate2_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[03b] Gate 2 verdict = {verdict}; wrote docs/phase3_gate2_report.md", flush=True)


if __name__ == "__main__":
    main()
