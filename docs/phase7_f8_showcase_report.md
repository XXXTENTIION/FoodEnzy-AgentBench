# FoodEnzy-AgentBench — Phase 7 (Track F8: Three Food-Antimicrobial-Enzyme Pure Dry-Lab Showcase)

> **100% Pure Dry-Lab Verification**: All candidates below were ranked by frozen **`A3_FoodEnzyAgent`** (zero retraining) or folded offline via `Boltz-2.2.1` + `PROPKA3` on `codex-linux` RTX 4090.

## Case 1 — Acidic Fruit Juice (`M1_AcidJuice`, pH 2.5–3.5): T4 Phage Endolysin (`P00720`)
### Frozen `A3_FoodEnzyAgent` Top-5 Acid-Hardened Candidates
| Rank | Mutation | pH | Exp Target | Tier-1 | Boltz-2 pTM | ipTM | iso-pH PROPKA | 5 ns MD RMSD (Å) | GBSA (kcal/mol) | Lac Intrusion | ORCA r2SCAN-3c (kcal/mol) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `A82P` | 2.00 | `+0.30` | `+1.444` | `0.9646` | `0.8891` | `+2.54` | `—` | `—` | `—` | `—` |
| 2 | `I3L` | 2.50 | `+0.90` | `+1.424` | `0.9428` | `0.7921` | `+0.75` | `1.19` | `-22.57` | `0.280` | `—` |
| 3 | `K48A` | 3.00 | `-0.32` | `+1.069` | `0.9551` | `0.8447` | `+2.12` | `—` | `—` | `—` | `—` |
| 4 | `D92N` | 2.00 | `-0.60` | `+0.862` | `0.9450` | `0.7968` | `-1.24` | `—` | `—` | `—` | `—` |
| 5 | `K60H` | 2.00 | `-0.55` | `+0.534` | `0.9483` | `0.8060` | `+1.51` | `—` | `—` | `—` | `—` |

### Case 1 Negative Controls & Physics-Vetoed Variants (Pocket Collapse / Acid Sign-Flips)
| Mutation | Exp Target (M1) | Boltz-2 ipTM | NAC Pass | iso-pH PROPKA | Vetoed by A3? |
|---|---:|---:|---:|---:|---:|
| `T157R` | `-0.60` | `0.8503` | `True` | `+2.04` | `False` |
| `N144H` | `-0.35` | `0.8480` | `True` | `+0.57` | `False` |
| `T115E` | `-0.35` | `0.8064` | `True` | `-0.13` | `False` |
| `T157D` | `-1.60` | `0.7750` | `False` | `+1.76` | `True` |
| `V87A` | `-2.05` | `0.7823` | `False` | `-0.55` | `True` |
| `I29A` | `-2.60` | `0.7546` | `False` | `+0.59` | `True` |

## Case 2 — Cold-Chain / 65 °C Pasteurized Dairy (`M4_ColdPasteur`, pH 6.4): HEWL E1105 (`P00698`)
### Frozen `A3_FoodEnzyAgent` Top-5 Thermally Stabilized, Catalytically Competent Candidates (All 4/4 `CYX` Disulfides Intact)
| Rank | Mutation | Exp ΔTm (°C) | StabilityArc | Tier-1 | Boltz-2 pTM | ipTM | Disulfides | 65 °C MD RMSD (Å) | GBSA (kcal/mol) | ORCA r2SCAN-3c (kcal/mol) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `A31L` | `+4.70` | `+0.536` | `+1.787` | `0.9565` | `0.8793` | `4` | `0.99` | `-15.36` | `39.80` |
| 2 | `A31I` | `+3.60` | `+0.405` | `+1.227` | `0.9593` | `0.8892` | `4` | `0.94` | `-19.57` | `—` |
| 3 | `A31V` | `+3.10` | `+0.378` | `+1.029` | `0.9633` | `0.8987` | `4` | `1.14` | `-32.45` | `—` |
| 4 | `H15L` | `+2.00` | `+0.694` | `+1.068` | `0.9643` | `0.9013` | `4` | `0.89` | `-17.16` | `48.64` |
| 5 | `G102R` | `+1.00` | `+0.251` | `+1.131` | `0.9603` | `0.8885` | `4` | `0.83` | `-16.37` | `55.55` |

### Case 2 Stability-Only Dead-Catalyst Traps Automatically Vetoed by `A3` (On HEWL AcidBeverage)
| Record ID | Mutation | Exp Stability | StabilityArc (False High!) | Dyad Intact | NAC Pass | A3 Vetoed? |
|---|---|---:|---:|---:|---:|---:|
| `FEAB_MUT_P00698_E53A_M1_AcidJuice` | `E35A` | `+1.27` | `+1.021` | `False` | `False` | **`True`** |
| `FEAB_MUT_P00698_E53A_M1b_MildAcid` | `E35A` | `+1.66` | `+1.021` | `False` | `False` | **`True`** |
| `FEAB_MUT_P00698_E53H_M1_AcidJuice` | `E35H` | `-2.94` | `+0.897` | `False` | `False` | **`True`** |
| `FEAB_MUT_P00698_E53H_M1b_MildAcid` | `E35H` | `-1.56` | `+0.897` | `False` | `False` | **`True`** |
| `FEAB_MUT_P00698_E53Q_M1_AcidJuice` | `E35Q` | `-0.47` | `+1.241` | `False` | `False` | **`True`** |
| `FEAB_MUT_P00698_E53Q_M1b_MildAcid` | `E35Q` | `+0.48` | `+1.241` | `False` | `False` | **`True`** |

## Case 3 — Scarce Foodborne Pathogens (`L. monocytogenes`, `B. cereus`, `C. sakazakii`): `iOMP` Food-Grade Endolysin + `MetaPrefix` De Novo Tails (Offline Boltz-2 + PROPKA3 Validated in `45.23s`)
| Design ID | Type | Pathogen | Len | Oracle MIC (μM) | Tail $\mu_H$ | Max ID GRAMPA | Boltz-2 pLDDT | Boltz-2 pTM | PROPKA pI | Charge (pH 4.0 / 6.5 / 7.0) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `GEN_L_monocytogenes_22` | `MetaPrefix_DeNovo_Tail` | `L_monocytogenes` | 34 | `1.63` | `0.358` | `0.00` | **`78.2`** | `0.454` | `14.0` | `+16 / +16 / +16` |
| `GEN_L_monocytogenes_10` | `MetaPrefix_DeNovo_Tail` | `L_monocytogenes` | 28 | `2.22` | `0.244` | `0.00` | **`70.6`** | `0.376` | `14.0` | `+15 / +15 / +15` |
| `GEN_B_cereus_12` | `MetaPrefix_DeNovo_Tail` | `B_cereus` | 33 | `5.06` | `0.173` | `0.00` | **`65.6`** | `0.264` | `14.0` | `+15 / +5 / +4` |
| `GEN_B_cereus_08` | `MetaPrefix_DeNovo_Tail` | `B_cereus` | 35 | `5.77` | `0.175` | `0.00` | **`64.5`** | `0.297` | `7.82` | `+17 / +0 / -1` |
| `GEN_C_sakazakii_04` | `MetaPrefix_DeNovo_Tail` | `C_sakazakii` | 36 | `0.86` | `0.541` | `0.00` | **`86.4`** | `0.540` | `12.87` | `+18 / +11 / +11` |
| `GEN_C_sakazakii_05` | `MetaPrefix_DeNovo_Tail` | `C_sakazakii` | 36 | `0.88` | `0.612` | `0.00` | **`95.0`** | `0.680` | `14.0` | `+18 / +18 / +18` |
| `CHIMERA_1_L_monocytogenes` | `iOMP_Endolysin_MetaPrefix_Chimera` | `L_monocytogenes` | 189 | `1.63` | `0.358` | `0.00` | **`40.3`** | `0.223` | `10.96` | `+36 / +25 / +25` |
| `CHIMERA_2_B_cereus` | `iOMP_Endolysin_MetaPrefix_Chimera` | `B_cereus` | 247 | `5.06` | `0.173` | `0.00` | **`43.3`** | `0.366` | `10.52` | `+38 / +24 / +24` |
| `CHIMERA_3_C_sakazakii` | `iOMP_Endolysin_MetaPrefix_Chimera` | `C_sakazakii` | 172 | `0.86` | `0.541` | `0.00` | **`45.8`** | `0.432` | `11.35` | `+31 / +15 / +15` |
