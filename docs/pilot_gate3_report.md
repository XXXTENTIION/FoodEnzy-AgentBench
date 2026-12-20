# FoodEnzy-AgentBench — Phase 4 (Gate 3 Pilot) Stop/Go Audit Report

**Verdict: `CONDITIONAL_GO`**

## 1. Pipeline Completion & Integrity
- Boltz-2.2.1 Offline Holo + Apo Complexes: **25/25** (mean ipTM = `0.8578`, NAC pass = `23/25`)
- Explicit Food-Matrix Amber24 MD (`ff19SB` + `OPC` + `GAFF2` + `PROPKA3` + `packmol` + `MM-GBSA igb=8`, **5.0 ns** each): **35/35** (`30` variant–matrix pairs + `5` WT matrix baselines)
- `GFN2-xTB` Catalytic Barrier Scans (`3` MD snapshots/case = `105` scans): **35/35**
- `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` DFT Calibration: **12/12** | Spearman $\rho$ = **`0.6294`** ($p=2.83e-02$), raw MAE = `5.09` kcal/mol, relative $\Delta\Delta E^\ddagger$ MAE = `4.28` kcal/mol

## 2. Overall Ranking Performance (N = 30 Pilot Variant–Matrix Pairs)
| Predictor | Spearman $\rho$ | NDCG@10 | Recall@10 |
|---|---:|---:|---:|
| `StabilityArc_ZeroShot` | `0.6937` | `0.7579` | `0.6000` |
| `Tier1_Consensus_Static` | `0.7487` | `0.8656` | `0.5000` |
| `Boltz2_HoloApo_ZS` | `-0.0761` | `0.5392` | `0.4000` |
| `Matrix_PROPKA_MD_ZS` | `0.1051` | `0.6004` | `0.3000` |
| `Multiscale_ZeroShot` | `0.7364` | `0.8553` | `0.4000` |
| `Multiscale_LOOCV_Ridge` | `0.7242` | `0.7838` | `0.6000` |

- Paired bootstrap (`Multiscale_ZeroShot` vs `Tier1_Consensus_Static`): $\Delta\rho = -0.0123$ (95% CI `[-0.1667, +0.1445]`, one-sided $p=0.5780$)
- Paired bootstrap (`Multiscale_LOOCV_Ridge` vs `Tier1_Consensus_Static`): $\Delta\rho = -0.0245$ (95% CI `[-0.2959, +0.2257]`, one-sided $p=0.5740$)

## 3. Per-Stratum Ranking Spearman
| Stratum | N | StabilityArc | Tier-1 Static | Boltz-2 ZS | Matrix MD/PROPKA ZS | Multiscale ZS | Multiscale LOOCV |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P00698_M1_AcidJuice` | 4 | `0.8` | `0.8` | `-0.4` | `-0.4` | `0.8` | `1.0` |
| `P00698_M4_ColdPasteur` | 6 | `1.0` | `1.0` | `-0.3714` | `-0.2` | `0.7714` | `0.9429` |
| `P00720_M0_Buffer` | 6 | `0.7143` | `0.6` | `-0.2571` | `-0.6571` | `-0.0857` | `0.1429` |
| `P00720_M1_AcidJuice` | 12 | `0.7846` | `0.5359` | `-0.1926` | `-0.0595` | `0.7321` | `0.8511` |

## 4. Acid-vs-Neutral Pair Shift Audit (T4 Endolysin `P00720` — Exact iso-pH PROPKA3 & Explicit Matrix MD)
- 6-pair Acid-vs-Neutral Shift Spearman (`iso-pH PROPKA3` vs Exp): **$\rho = 0.8857$** ($p=0.0188$); `Multiscale_ZS`: $\rho = 0.4857$; Static `Tier-1`: **undefined (`0.000` shift on all pairs)**.
- Sign-flip mutants resolved (`T157R`, `T115E`, `N144H`): Static Tier-1 **`0/3`** vs iso-pH PROPKA3 **`3/3`** vs Multiscale **`3/3`**.

| Mutation | Exp Sign-Flip? | Exp M1 | Exp M0 | Exp Shift (M1-M0) | Tier-1 Shift | iso-pH PROPKA Shift | Matrix MD Shift | Multiscale Shift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T157R` | `True` | `-0.60` | `+0.70` | `-1.30` | `+0.000` | `-2.73` | `-1.680` | `-0.984` |
| `T115E` | `True` | `-0.35` | `+0.30` | `-0.65` | `+0.000` | `-0.20` | `-0.627` | `-0.343` |
| `N144H` | `True` | `-0.35` | `+0.10` | `-0.45` | `+0.000` | `-1.09` | `-2.066` | `-1.146` |
| `S117A` | `False` | `+1.28` | `+1.20` | `+0.09` | `+0.000` | `-0.14` | `-0.594` | `-0.389` |
| `E108V` | `False` | `+1.20` | `+1.10` | `+0.10` | `+0.000` | `+0.71` | `+0.438` | `+0.305` |
| `I3W` | `False` | `-16.40` | `-2.80` | `-13.60` | `+0.000` | `-1.10` | `-1.385` | `-0.750` |

## 5. Catalytic-Loss vs Stability Tradeoff Audit (`HEWL E35A / E35H`)
| Record ID | Mut | Matrix | Exp Stability | StabilityArc | Boltz-2 NAC Pass | MD NAC55 | Dyad Intact | Flagged? |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `FEAB_MUT_P00698_E53H_M1_AcidJuice` | `E35H` | `M1_AcidJuice` | `-2.94` | `+0.90` | `False` | `0.000` | `False` | `True` |
| `FEAB_MUT_P00698_E53A_M1_AcidJuice` | `E35A` | `M1_AcidJuice` | `+1.27` | `+1.02` | `False` | `0.000` | `False` | `True` |
| `FEAB_MUT_P00698_E53A_M0_Buffer` | `E35A` | `M0_Buffer` | `+1.20` | `+1.02` | `False` | `0.000` | `False` | `True` |
