# FoodEnzy-AgentBench — Phase 5 (Tracks F4–F6 Full) Consolidated Report

## 1. Multi-Scale Coverage Across 3 Antimicrobial Muramidases (`P00720`, `P00698`, `P61626`)
- **Master Feature Store (`f4_f6_master_table.parquet`)**: **`340`** `(enzyme, mutant, matrix)` records (all with verified `Tier-1` + `F4 Boltz-2` + exact `iso-pH PROPKA3`)
- **Track F4 (`Boltz-2.2.1` Offline Holo + Apo + Affinity)**: **`155`** unique complexes (`25` Pilot + `130` Phase 5), mean `ipTM = 0.8498`, `NAC pass = 136/155`
- **Track F5 (Explicit Food-Matrix `Amber24` MD + `PROPKA3` + `packmol` + `MM-GBSA igb=8`)**: **`92`** total simulations (`35` × 5.0 ns Pilot + `57` × 3.0 ns Phase 5, including **36/36 HEWL `M4_ColdPasteur` 65 °C**, **33 T4L**, **12 Human Lysozyme**, and `7` WT baselines)
- **Track F6 (`GFN2-xTB` Catalytic Gate + `ORCA 5.0.4 r2SCAN-3c CPCM(Water)` DFT)**: **`92`** `GFN2-xTB` scans + **`27`** `ORCA 5.0.4 r2SCAN-3c` 8-core MPI DFT barriers (**Spearman $\rho = 0.4725$**, $p = 1.28e-02$, Pearson $r = 0.5356$, relative $\Delta\Delta E^\ddagger$ MAE = `4.71` kcal/mol)

## 2. Per-Stratum Ranking Spearman (N = 340 Records)
| Enzyme × Matrix | N | MD | StabilityArc | Tier-1 Static | Boltz-2 pTM | iso-pH PROPKA | Tier1+PROPKA | Adaptive Multiscale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P00698_M0_Buffer` | 54 | 2 | `0.3698` | `0.7365` | `0.1523` | `0.1376` | `0.7255` | `0.7227` |
| `P00698_M1_AcidJuice` | 13 | 4 | `0.2253` | `0.5659` | `0.0083` | `0.1099` | `0.5824` | `0.5824` |
| `P00698_M1b_MildAcid` | 15 | 0 | `0.5094` | `0.538` | `-0.043` | `0.2449` | `0.6166` | `0.613` |
| `P00698_M4_ColdPasteur` | 36 | 36 | `0.0572` | `0.6328` | `0.2018` | `0.1185` | `0.6079` | `0.6146` |
| `P00720_M0_Buffer` | 47 | 12 | `0.771` | `0.7499` | `0.2372` | `0.1316` | `0.7414` | `0.7429` |
| `P00720_M1_AcidJuice` | 56 | 21 | `0.727` | `0.7137` | `0.0927` | `-0.0256` | `0.6418` | `0.6559` |
| `P00720_M1b_MildAcid` | 28 | 0 | `0.7911` | `0.7369` | `0.2811` | `0.1955` | `0.5998` | `0.5823` |
| `P00720_M4_ColdPasteur` | 31 | 0 | `0.8739` | `0.8374` | `0.264` | `0.3921` | `0.8376` | `0.8376` |
| `P61626_M0_Buffer` | 30 | 5 | `0.5571` | `0.6951` | `0.1052` | `-0.1215` | `0.6982` | `0.7405` |
| `P61626_M1_AcidJuice` | 30 | 5 | `0.4769` | `0.5217` | `0.1645` | `-0.2152` | `0.5179` | `0.5085` |

## 3. Expanded Cross-Enzyme Acid-vs-Neutral Pair Shift Audit
- Total paired `M1_AcidJuice` vs `M0_Buffer` mutants across `P00720`, `P61626`, `P00698`: **`79`**
- Global `iso-pH PROPKA3` shift vs Experimental `(M1 - M0)` shift: **Spearman $\rho = 0.3382$** ($p = 2.30e-03$); static Tier-1 shift = `0.000` (undefined)
- Experimental sign-flip mutants resolved by `iso-pH PROPKA3`: **`6/8`** (static Tier-1: `0/8`)

## 4. HEWL `M4_ColdPasteur` (65 °C, N = 36/36 Complete) Audit
- `StabilityArc`: `0.0572` | `Tier1_Consensus`: `0.6328` | `Boltz2_pTM`: `0.2018` | `MD -ΔRMSD`: `0.0251` | `MD ΔHbonds`: `-0.0124` | `Adaptive Multiscale`: **`0.6146`**
