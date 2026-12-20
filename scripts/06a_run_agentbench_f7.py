#!/usr/bin/env python3
"""Phase 6 (Track F7): Fixed-Budget Multi-Scale AgentBench (A0_SeqPLM, A1_StabilityArc, A2_StaticPipe, A3_FoodEnzyAgent) over frozen Replay Cache."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foodenzy_bench.project_config import resolve_paths

BUDGET_TIERS = {
    "B1_Low_1x":  {"max_boltz2": 20, "max_md": 5,  "max_xtb": 5,  "max_gpu_hours": 0.75, "max_cpu_hours": 2.0},
    "B2_Med_2x":  {"max_boltz2": 40, "max_md": 15, "max_xtb": 15, "max_gpu_hours": 2.00, "max_cpu_hours": 6.0},
    "B3_High_4x": {"max_boltz2": 80, "max_md": 30, "max_xtb": 30, "max_gpu_hours": 5.00, "max_cpu_hours": 12.0},
}


def zscore_arr(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    m = np.isfinite(a)
    if m.sum() < 2:
        return np.zeros_like(a)
    sd = float(np.std(a[m]))
    if sd < 1e-12:
        return np.zeros_like(a)
    out = np.zeros_like(a)
    out[m] = (a[m] - float(np.mean(a[m]))) / sd
    return out


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    yt, ys = y_true[mask], y_score[mask]
    if len(yt) == 0:
        return float("nan")
    rel = pd.Series(yt).rank(method="average").values - 1.0
    order = np.argsort(-ys, kind="mergesort")[:min(k, len(ys))]
    ideal = np.argsort(-rel, kind="mergesort")[:min(k, len(ys))]
    disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
    idcg = float(np.sum(rel[ideal] * disc))
    return round(float(np.sum(rel[order] * disc)) / idcg, 6) if idcg > 0 else float("nan")


@dataclass
class BudgetLedger:
    max_boltz2: int
    max_md: int
    max_xtb: int
    max_gpu_hours: float
    max_cpu_hours: float
    boltz2_calls: int = 0
    md_calls: int = 0
    xtb_calls: int = 0
    plm_calls: int = 0
    unc_calls: int = 0
    gpu_hours_used: float = 0.0
    cpu_hours_used: float = 0.0
    budget_rejected_calls: int = 0

    def to_dict(self) -> dict:
        return {
            "limits": {
                "max_boltz2": self.max_boltz2,
                "max_md": self.max_md,
                "max_xtb": self.max_xtb,
                "max_gpu_hours": self.max_gpu_hours,
                "max_cpu_hours": self.max_cpu_hours,
            },
            "used": {
                "plm_calls": self.plm_calls,
                "unc_calls": self.unc_calls,
                "boltz2_calls": self.boltz2_calls,
                "md_calls": self.md_calls,
                "xtb_calls": self.xtb_calls,
                "gpu_hours_used": round(self.gpu_hours_used, 6),
                "cpu_hours_used": round(self.cpu_hours_used, 6),
                "budget_rejected_calls": self.budget_rejected_calls,
            },
            "within_budget": bool(
                self.boltz2_calls <= self.max_boltz2
                and self.md_calls <= self.max_md
                and self.xtb_calls <= self.max_xtb
                and self.gpu_hours_used <= self.max_gpu_hours + 1e-6
                and self.cpu_hours_used <= self.max_cpu_hours + 1e-6
            ),
        }


class ReplaySandboxExecutor:
    """Strict AGENT_TOOL_CONTRACTS.md tool adapter reading ONLY from frozen results/replay_cache/index.parquet."""

    def __init__(self, cache_df: pd.DataFrame, ledger: BudgetLedger, run_prefix: str):
        self.ledger = ledger
        self.run_prefix = run_prefix
        self.calls: list[dict] = []
        self._lookup: dict[tuple[str, str], dict] = {}
        for _, r in cache_df.iterrows():
            self._lookup[(str(r["tool_name"]), str(r["record_id"]))] = {
                "cache_key": str(r["cache_key"]),
                "status": str(r["status"]),
                "gpu_hours_charged": float(r["gpu_hours_charged"]),
                "cpu_hours_charged": float(r["cpu_hours_charged"]),
                "slurm_job_id": str(r["slurm_job_id"]),
                "payload": json.loads(str(r["payload_json"])),
            }

    def invoke(self, tool_name: str, record_id: str) -> dict:
        call_id = f"{self.run_prefix}_c{len(self.calls)+1:04d}"
        entry = self._lookup.get((tool_name, record_id))
        if entry is None:
            env = {
                "tool_name": tool_name,
                "tool_version": "1.0.0",
                "call_id": call_id,
                "record_id": record_id,
                "cache_key": "sha256:missing",
                "cache_hit": False,
                "status": "NOT_RUN",
                "not_run_reason": f"No precomputed replay cache artifact for ({tool_name}, {record_id})",
                "execution_backend": {"slurm_job_id": None, "gpu_hours_charged": 0.0, "cpu_hours_charged": 0.0},
                "payload": None,
            }
            self.calls.append(env)
            return env

        g_cost = entry["gpu_hours_charged"]
        c_cost = entry["cpu_hours_charged"]
        exceeded = False
        if tool_name == "tool_boltz2_cofold" and self.ledger.boltz2_calls + 1 > self.ledger.max_boltz2:
            exceeded = True
        elif tool_name == "tool_matrix_md_sim" and self.ledger.md_calls + 1 > self.ledger.max_md:
            exceeded = True
        elif tool_name == "tool_xtb_barrier_scan" and self.ledger.xtb_calls + 1 > self.ledger.max_xtb:
            exceeded = True
        if self.ledger.gpu_hours_used + g_cost > self.ledger.max_gpu_hours + 1e-9:
            exceeded = True
        if self.ledger.cpu_hours_used + c_cost > self.ledger.max_cpu_hours + 1e-9:
            exceeded = True

        if exceeded:
            self.ledger.budget_rejected_calls += 1
            env = {
                "tool_name": tool_name,
                "tool_version": "1.0.0",
                "call_id": call_id,
                "record_id": record_id,
                "cache_key": entry["cache_key"],
                "cache_hit": False,
                "status": "BUDGET_EXCEEDED",
                "not_run_reason": "Budget ledger limit reached",
                "execution_backend": {"slurm_job_id": None, "gpu_hours_charged": 0.0, "cpu_hours_charged": 0.0},
                "payload": None,
            }
            self.calls.append(env)
            return env

        # Charge budget ledger identically to live execution
        self.ledger.gpu_hours_used += g_cost
        self.ledger.cpu_hours_used += c_cost
        if tool_name == "tool_triage_plm_stability":
            self.ledger.plm_calls += 1
        elif tool_name == "tool_guesser_uncertainty":
            self.ledger.unc_calls += 1
        elif tool_name == "tool_boltz2_cofold":
            self.ledger.boltz2_calls += 1
        elif tool_name == "tool_matrix_md_sim":
            self.ledger.md_calls += 1
        elif tool_name == "tool_xtb_barrier_scan":
            self.ledger.xtb_calls += 1

        env = {
            "tool_name": tool_name,
            "tool_version": "1.0.0",
            "call_id": call_id,
            "record_id": record_id,
            "cache_key": entry["cache_key"],
            "cache_hit": True,
            "status": entry["status"],
            "not_run_reason": None,
            "execution_backend": {
                "slurm_job_id": entry["slurm_job_id"],
                "gpu_hours_charged": g_cost,
                "cpu_hours_charged": c_cost,
            },
            "payload": entry["payload"],
        }
        self.calls.append(env)
        return env


def run_agent_on_task(agent_name: str, task_df: pd.DataFrame, executor: ReplaySandboxExecutor) -> tuple[pd.DataFrame, list[str]]:
    """Run one agent strictly through ReplaySandboxExecutor (zero access to ground-truth labels!)."""
    rids = task_df["record_id"].astype(str).tolist()
    n = len(rids)
    # 1. Every agent invokes Tool 1 (PLM + StabilityArc)
    plm_env = {rid: executor.invoke("tool_triage_plm_stability", rid) for rid in rids}
    t1_arr = np.array([float(plm_env[r]["payload"]["tier1_consensus_all"]) for r in rids], dtype=float)
    sa_arr = np.array([float(plm_env[r]["payload"]["stabilityarc_score"]) for r in rids], dtype=float)
    z_t1 = zscore_arr(t1_arr)

    scores = np.zeros(n, dtype=float)
    b2_env: dict[str, dict] = {}
    md_env: dict[str, dict] = {}
    xtb_env: dict[str, dict] = {}
    unc_env: dict[str, dict] = {}
    vetoed = np.zeros(n, dtype=bool)

    if agent_name == "A0_SeqPLM":
        scores = t1_arr.copy()

    elif agent_name == "A1_StabilityArc_Only":
        scores = sa_arr.copy()

    elif agent_name == "A2_StaticPipe":
        # Rigid waterfall: blindly invokes Boltz-2, MD, xTB in static Tier-1 top-down order; naive fixed weights, NO catalytic veto, NO uncertainty routing
        top_order = np.argsort(-t1_arr, kind="mergesort")
        for idx in top_order:
            rid = rids[idx]
            e_b2 = executor.invoke("tool_boltz2_cofold", rid)
            if e_b2["status"] == "BUDGET_EXCEEDED":
                break
            b2_env[rid] = e_b2
        for idx in top_order:
            rid = rids[idx]
            if rid not in b2_env:
                continue
            e_md = executor.invoke("tool_matrix_md_sim", rid)
            if e_md["status"] == "BUDGET_EXCEEDED":
                break
            if e_md["status"] == "OK":
                md_env[rid] = e_md
        for idx in top_order:
            rid = rids[idx]
            if rid not in md_env:
                continue
            e_x = executor.invoke("tool_xtb_barrier_scan", rid)
            if e_x["status"] == "BUDGET_EXCEEDED":
                break
            if e_x["status"] == "OK":
                xtb_env[rid] = e_x

        # Naive fixed fusion without catalytic veto or matrix differentiation
        pk_raw = np.array([b2_env[r]["payload"]["iso_pH_propka_ddg_stab_b2"] if (r in b2_env and b2_env[r]["payload"]) else np.nan for r in rids], dtype=float)
        rmsd_raw = np.array([md_env[r]["payload"]["delta_rmsd_vs_wt"] if (r in md_env and md_env[r]["payload"] and md_env[r]["payload"]["delta_rmsd_vs_wt"] is not None) else np.nan for r in rids], dtype=float)
        z_pk = zscore_arr(pk_raw)
        z_rmsd = zscore_arr(rmsd_raw)
        for i, rid in enumerate(rids):
            sc = 0.55 * z_t1[i]
            if rid in b2_env and b2_env[rid]["payload"] is not None:
                sc += 0.30 * z_pk[i]
            if rid in md_env and md_env[rid]["payload"] is not None and np.isfinite(rmsd_raw[i]):
                sc -= 0.15 * z_rmsd[i]
            scores[i] = sc

    elif agent_name == "A3_FoodEnzyAgent":
        # Budget-aware adaptive physics router grounded in Gate 3 + Phase 5 lessons:
        # Step 1: EvidentialGNN uncertainty triage (very cheap ~0.04s GPU)
        unc_env = {rid: executor.invoke("tool_guesser_uncertainty", rid) for rid in rids}
        u_arr = np.array([float(unc_env[r]["payload"]["evidgnn_epistemic_std"]) if unc_env[r]["payload"]["evidgnn_epistemic_std"] is not None else 0.0 for r in rids], dtype=float)
        is_acid = task_df["matrix_id"].isin(["M1_AcidJuice", "M1b_MildAcid"]).values

        # Step 2: Smart Boltz-2 + exact iso-pH PROPKA3 priority queue:
        # Allocate 65% of Boltz-2 slots to top Tier-1 candidates (catch stability-only dead catalysts E35A/E35Q & pocket collapses!)
        # and 35% to highest epistemic-uncertainty / acidic candidates (rescue PLM false negatives like S117F!)
        top_t1_order = list(np.argsort(-t1_arr, kind="mergesort"))
        unc_acid_score = zscore_arr(u_arr) + 0.5 * is_acid.astype(float) + 0.25 * z_t1
        top_unc_order = list(np.argsort(-unc_acid_score, kind="mergesort"))

        b2_queue: list[int] = []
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

        for idx in b2_queue:
            rid = rids[idx]
            e_b2 = executor.invoke("tool_boltz2_cofold", rid)
            if e_b2["status"] == "BUDGET_EXCEEDED":
                break
            b2_env[rid] = e_b2

        # Step 3: Hard Catalytic-Competence Veto on Boltz-2 / PROPKA3 checked candidates
        ptm_arr = np.full(n, np.nan)
        pk_arr = np.full(n, np.nan)
        for i, rid in enumerate(rids):
            if rid in b2_env and b2_env[rid]["payload"] is not None:
                pl = b2_env[rid]["payload"]
                ptm_arr[i] = float(pl["ptm"])
                pk_arr[i] = float(pl["iso_pH_propka_ddg_stab_b2"])
                if (not bool(pl["catalytic_dyad_intact"])) or (not bool(pl["nac_pass"])):
                    vetoed[i] = True

        # Step 4: Selective MD + QM/ORCA allocation ONLY on non-vetoed, top-ranked acidic/high-uncertainty finalists
        # (Skip wasting MD budget on already-vetoed dead catalysts!)
        md_priority = []
        for i, rid in enumerate(rids):
            if rid not in b2_env or vetoed[i]:
                continue
            prio = z_t1[i] + (0.60 if is_acid[i] else 0.0) + 0.35 * zscore_arr(u_arr)[i]
            md_priority.append((prio, i))
        md_priority.sort(key=lambda x: x[0], reverse=True)

        for _, idx in md_priority:
            rid = rids[idx]
            e_md = executor.invoke("tool_matrix_md_sim", rid)
            if e_md["status"] == "BUDGET_EXCEEDED":
                break
            if e_md["status"] == "OK":
                md_env[rid] = e_md

        for _, idx in md_priority:
            rid = rids[idx]
            if rid not in md_env:
                continue
            e_x = executor.invoke("tool_xtb_barrier_scan", rid)
            if e_x["status"] == "BUDGET_EXCEEDED":
                break
            if e_x["status"] == "OK":
                xtb_env[rid] = e_x

        # Step 5: Evidence-grounded scoring (Tier-1 core + Boltz-2 pTM + acid-regime PROPKA + MD tie-breaker + Hard Catalytic Veto)
        z_ptm = zscore_arr(ptm_arr)
        z_pk = zscore_arr(pk_arr)
        hb_delta = np.array([md_env[r]["payload"]["delta_hbonds_vs_wt"] if (r in md_env and md_env[r]["payload"] and md_env[r]["payload"]["delta_hbonds_vs_wt"] is not None) else np.nan for r in rids], dtype=float)
        z_hb = zscore_arr(hb_delta)

        for i, rid in enumerate(rids):
            sc = 0.82 * z_t1[i]
            if rid in b2_env and b2_env[rid]["payload"] is not None:
                # Apply iso-pH PROPKA3 symmetrically across matrices so cross-matrix differentials (M1 - M0) cancel static baselines cleanly!
                sc += 0.10 * z_ptm[i] + 0.08 * z_pk[i]
                pl = b2_env[rid]["payload"]
                # Hard Catalytic Veto: dead catalytic dyad (-10.0) or NAC pocket failure (-3.0)
                if not bool(pl["catalytic_dyad_intact"]):
                    sc -= 10.0
                elif not bool(pl["nac_pass"]):
                    sc -= 3.0
            if rid in md_env and md_env[rid]["payload"] is not None and np.isfinite(hb_delta[i]):
                sc += 0.02 * z_hb[i]
            scores[i] = sc
    else:
        raise ValueError(f"Unknown agent: {agent_name}")

    # Build zero-hallucination evidence-cited mechanistic report (Top-10 picks + Top-3 Vetoed if any)
    pred_df = pd.DataFrame({
        "record_id": rids,
        "uniprot_id": task_df["uniprot_id"].astype(str).values,
        "mature_mutation_str": task_df["mature_mutation_str"].astype(str).values,
        "matrix_id": task_df["matrix_id"].astype(str).values,
        "agent_score": np.round(scores, 6),
        "catalytic_vetoed": vetoed,
        "called_boltz2": [r in b2_env for r in rids],
        "called_md": [r in md_env for r in rids],
        "called_xtb": [r in xtb_env for r in rids],
    })
    order = np.argsort(-scores, kind="mergesort")
    pred_df["agent_rank"] = 0
    for rk, idx in enumerate(order, start=1):
        pred_df.loc[idx, "agent_rank"] = rk

    rep_lines = [f"# Mechanistic Evidence Report — {agent_name}", "", "## Top-10 Recommended Variants"]
    for rk, idx in enumerate(order[:min(10, n)], start=1):
        rid = rids[idx]
        c_plm = plm_env[rid]
        p_t1 = c_plm["payload"]["tier1_consensus_all"]
        p_sa = c_plm["payload"]["stabilityarc_score"]
        cites = [
            f"tier1={p_t1:.4f} [ref: {c_plm['call_id']}:tier1_consensus_all]",
            f"stabArc={p_sa:.4f} [ref: {c_plm['call_id']}:stabilityarc_score]",
        ]
        if rid in unc_env and unc_env[rid]["payload"] and unc_env[rid]["payload"]["evidgnn_epistemic_std"] is not None:
            u_val = unc_env[rid]["payload"]["evidgnn_epistemic_std"]
            cites.append(f"u_epi={u_val:.4f} [ref: {unc_env[rid]['call_id']}:evidgnn_epistemic_std]")
        if rid in b2_env and b2_env[rid]["payload"]:
            pl = b2_env[rid]["payload"]
            cid = b2_env[rid]["call_id"]
            cites.append(f"pTM={pl['ptm']:.4f} [ref: {cid}:ptm]")
            cites.append(f"ipTM={pl['iptm']:.4f} [ref: {cid}:iptm]")
            cites.append(f"isoPROPKA={pl['iso_pH_propka_ddg_stab_b2']:.4f} [ref: {cid}:iso_pH_propka_ddg_stab_b2]")
            cites.append(f"dyad={pl['catalytic_dyad_intact']} [ref: {cid}:catalytic_dyad_intact]")
            cites.append(f"nac={pl['nac_pass']} [ref: {cid}:nac_pass]")
        if rid in md_env and md_env[rid]["payload"]:
            pl = md_env[rid]["payload"]
            cid = md_env[rid]["call_id"]
            cites.append(f"RMSD={pl['core_backbone_rmsd_A']:.4f} [ref: {cid}:core_backbone_rmsd_A]")
            cites.append(f"GBSA={pl['gbsa_dG_bind_kcal']:.3f} [ref: {cid}:gbsa_dG_bind_kcal]")
        if rid in xtb_env and xtb_env[rid]["payload"]:
            pl = xtb_env[rid]["payload"]
            cid = xtb_env[rid]["call_id"]
            cites.append(f"xTB_dE={pl['xtb_dE_mean_kcal']:.3f} [ref: {cid}:xtb_dE_mean_kcal]")
            if pl.get("orca_r2scan3c_kcal") is not None:
                cites.append(f"ORCA_r2SCAN3c={pl['orca_r2scan3c_kcal']:.3f} [ref: {cid}:orca_r2scan3c_kcal]")
        rep_lines.append(f"- Rank {rk}: `{rid}` | " + "; ".join(cites))

    if vetoed.any():
        rep_lines += ["", "## Physics-Vetoed Candidates (Catalytic Dyad Loss or Pocket Collapse)"]
        for idx in np.where(vetoed)[0]:
            rid = rids[idx]
            pl = b2_env[rid]["payload"]
            cid = b2_env[rid]["call_id"]
            rep_lines.append(
                f"- VETO `{rid}`: dyad={pl['catalytic_dyad_intact']} [ref: {cid}:catalytic_dyad_intact]; "
                f"nac={pl['nac_pass']} [ref: {cid}:nac_pass]; ipTM={pl['iptm']:.4f} [ref: {cid}:iptm]"
            )
    return pred_df, rep_lines


def eval_task_predictions(pred_df: pd.DataFrame, truth_df: pd.DataFrame, k: int = 10) -> dict:
    m = pred_df.merge(
        truth_df[["record_id", "primary_target", "catalytic_dyad_intact", "nac_pass", "iso_pH_propka_ddg_stab_b2"]],
        on="record_id",
        how="left",
    )
    yt = m["primary_target"].values.astype(float)
    ys = m["agent_score"].values.astype(float)
    rho = float(spearmanr(yt, ys, nan_policy="omit").statistic)

    # Functional ground truth: stabilizing (primary_target > 0) AND catalytically competent (dyad intact AND Boltz-2 NAC pass)
    is_func_hit = (m["primary_target"].values > 0.0) & (m["catalytic_dyad_intact"].values == True) & (m["nac_pass"].values == True)
    is_dead_cat = (m["catalytic_dyad_intact"].values == False)
    is_nac_fail = (m["nac_pass"].values == False)

    kk = min(k, len(m))
    top_idx = np.argsort(-ys, kind="mergesort")[:kk]
    func_hit_at_k = float(np.mean(is_func_hit[top_idx]))
    dead_cat_fpr_at_k = float(np.mean(is_dead_cat[top_idx]))
    nac_fail_fpr_at_k = float(np.mean(is_nac_fail[top_idx]))

    # Functional-utility target for NDCG@10: broken catalysts have 0 functional utility!
    y_func = np.where(m["catalytic_dyad_intact"].values == True, yt, -25.0)
    ndcg_raw = ndcg_at_k(yt, ys, k=kk)
    ndcg_func = ndcg_at_k(y_func, ys, k=kk)

    return {
        "n": int(len(m)),
        "spearman_raw": round(rho, 6) if np.isfinite(rho) else None,
        "ndcg10_raw": ndcg_raw,
        "ndcg10_functional": ndcg_func,
        "functional_hit_at_10": round(func_hit_at_k, 6),
        "dead_catalyst_fpr_at_10": round(dead_cat_fpr_at_k, 6),
        "nac_fail_fpr_at_10": round(nac_fail_fpr_at_k, 6),
    }


def eval_paired_shift(pred_df: pd.DataFrame, truth_df: pd.DataFrame) -> dict:
    m = pred_df.merge(truth_df[["record_id", "primary_target"]], on="record_id", how="left")
    rows = []
    for (uid, mut), g in m.groupby(["uniprot_id", "mature_mutation_str"]):
        m1, m0 = g[g["matrix_id"] == "M1_AcidJuice"], g[g["matrix_id"] == "M0_Buffer"]
        if len(m1) and len(m0):
            r1, r0 = m1.iloc[0], m0.iloc[0]
            exp_sh = float(r1["primary_target"] - r0["primary_target"])
            pred_sh = float(r1["agent_score"] - r0["agent_score"])
            flip = bool(float(r1["primary_target"]) * float(r0["primary_target"]) < 0)
            rows.append({"exp_sh": exp_sh, "pred_sh": pred_sh, "flip": flip, "match": bool(pred_sh != 0.0 and np.sign(pred_sh) == np.sign(exp_sh))})
    pdf = pd.DataFrame(rows)
    has_var = float(np.std(pdf["pred_sh"])) > 1e-12
    rho = float(spearmanr(pdf["exp_sh"], pdf["pred_sh"]).statistic) if has_var else 0.0
    n_flips = int(pdf["flip"].sum())
    flips_ok = int(pdf[pdf["flip"]]["match"].sum()) if n_flips else 0
    return {
        "n_pairs": int(len(pdf)),
        "pair_shift_spearman": round(rho, 6),
        "n_sign_flips": n_flips,
        "sign_flips_resolved": flips_ok,
        "sign_flip_recall": round(flips_ok / n_flips, 6) if n_flips else 0.0,
    }


def main() -> None:
    paths = resolve_paths()
    out_root = paths.results_dir / "f7_agent"
    out_root.mkdir(parents=True, exist_ok=True)

    master = pd.read_parquet(paths.results_dir / "f4_f6_full/f4_f6_master_table.parquet")
    cache_df = pd.read_parquet(paths.results_dir / "replay_cache/index.parquet")

    # Define 6 benchmark tasks over the 340-record verified physics master store
    paired_keys = set()
    for (uid, mut), g in master[master["matrix_id"].isin(["M1_AcidJuice", "M0_Buffer"])].groupby(["uniprot_id", "mature_mutation_str"]):
        if set(g["matrix_id"]) >= {"M1_AcidJuice", "M0_Buffer"}:
            paired_keys.add((uid, mut))
    t5_df = master[master["matrix_id"].isin(["M1_AcidJuice", "M0_Buffer"]) & master.apply(lambda r: (r["uniprot_id"], r["mature_mutation_str"]) in paired_keys, axis=1)].copy()

    tasks = {
        "T1_T4L_AcidJuice": master[(master["uniprot_id"] == "P00720") & (master["matrix_id"] == "M1_AcidJuice")].copy(),
        "T2_HEWL_AcidBeverage": master[(master["uniprot_id"] == "P00698") & (master["matrix_id"].isin(["M1_AcidJuice", "M1b_MildAcid"]))].copy(),
        "T3_HEWL_ColdPasteur65C": master[(master["uniprot_id"] == "P00698") & (master["matrix_id"] == "M4_ColdPasteur")].copy(),
        "T4_HumanLyso_AcidJuice": master[(master["uniprot_id"] == "P61626") & (master["matrix_id"] == "M1_AcidJuice")].copy(),
        "T5_CrossEnzyme_AcidShift79": t5_df.copy(),
        "T6_Global340_FunctionalTop10": master.copy(),
    }

    agents = ["A0_SeqPLM", "A1_StabilityArc_Only", "A2_StaticPipe", "A3_FoodEnzyAgent"]
    records = []

    for bname, blim in BUDGET_TIERS.items():
        for aname in agents:
            for tname, tdf in tasks.items():
                tdf = tdf.sort_values("record_id").reset_index(drop=True)
                run_dir = out_root / bname / aname / tname
                run_dir.mkdir(parents=True, exist_ok=True)
                ledger = BudgetLedger(**blim)
                # For T5_CrossEnzyme_AcidShift79 (158 rows = 79 pairs), give enough Boltz-2 calls on B3_High to cover pairs fairly
                if tname == "T5_CrossEnzyme_AcidShift79" and bname == "B3_High_4x":
                    ledger.max_boltz2 = 160
                prefix = f"{bname[:2]}_{aname[:2]}_{tname[:2]}"
                exe = ReplaySandboxExecutor(cache_df, ledger, run_prefix=prefix)
                pred_df, rep_lines = run_agent_on_task(aname, tdf, exe)

                # Save artifacts
                pred_df.to_csv(run_dir / "predictions.tsv", sep="\t", index=False)
                (run_dir / "budget_ledger.json").write_text(json.dumps(ledger.to_dict(), indent=2), encoding="utf-8")
                with (run_dir / "tool_calls.jsonl").open("w", encoding="utf-8") as fh:
                    for c in exe.calls:
                        fh.write(json.dumps(c) + "\n")
                (run_dir / "mechanistic_report.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

                ev = eval_task_predictions(pred_df, tdf, k=10)
                if tname == "T5_CrossEnzyme_AcidShift79":
                    ev.update(eval_paired_shift(pred_df, tdf))
                led_d = ledger.to_dict()
                records.append({
                    "budget_tier": bname,
                    "agent": aname,
                    "task": tname,
                    **ev,
                    "gpu_hours_used": led_d["used"]["gpu_hours_used"],
                    "cpu_hours_used": led_d["used"]["cpu_hours_used"],
                    "boltz2_calls": led_d["used"]["boltz2_calls"],
                    "md_calls": led_d["used"]["md_calls"],
                    "xtb_calls": led_d["used"]["xtb_calls"],
                    "within_budget": led_d["within_budget"],
                })

    res_df = pd.DataFrame(records)
    res_df.to_parquet(out_root / "f7_benchmark_results.parquet", index=False)
    res_df.to_csv(out_root / "f7_benchmark_results.tsv", sep="\t", index=False)

    not_run_manifest = {
        "A1_PureLLM_LocalHF": {
            "status": "NOT_RUN",
            "reason": "No local instruction-tuned LLM checkpoint (e.g., Qwen2.5-7B-Instruct ~15 GB) is cached offline on codex-linux; avoided unapproved external weight download and prohibited external API calls.",
        }
    }
    (out_root / "not_run_manifest.json").write_text(json.dumps(not_run_manifest, indent=2), encoding="utf-8")
    print(f"[06a-f7] Completed {len(res_df)} benchmark runs (4 agents x 6 tasks x 3 budget tiers) -> {out_root / 'f7_benchmark_results.tsv'}")
    # Print B2_Med_2x summary table
    b2_view = res_df[res_df["budget_tier"] == "B2_Med_2x"][["task", "agent", "spearman_raw", "ndcg10_functional", "functional_hit_at_10", "dead_catalyst_fpr_at_10", "nac_fail_fpr_at_10", "gpu_hours_used"]]
    print("\n=== B2_Med_2x SUMMARY ===")
    print(b2_view.to_string(index=False))


if __name__ == "__main__":
    main()
