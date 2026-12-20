# FoodEnzy-AgentBench

**A Leakage-Free, Multi-Scale Benchmark and Budget-Aware Physics-Grounded Agent for Food Antibacterial Enzyme Engineering**

[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data_License-CC_BY_4.0-lightgrey.svg)](DATA_LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](requirements.txt)

## Overview

`FoodEnzy-AgentBench` is an open dry-lab benchmark and fixed-budget screening platform linking zero-leakage datasets, protein language models (PLMs), few-shot meta-learning, all-atom co-folding (`Boltz-2.2.1`), exact iso-pH electrostatics (`PROPKA3`), explicit food-matrix molecular dynamics (`Amber24` / portable `OpenMM 8.2`), semiempirical/DFT quantum mechanics (`GFN2-xTB` calibrated against `ORCA 5.0.4 r2SCAN-3c//GFN2-xTB`), and deterministic budget-aware agent evaluation (`F7`).

Unlike neutral-buffer stability suites, `FoodEnzy-AgentBench` evaluates antimicrobial enzymes (bacteriophage T4 endolysin `P00720`, hen egg-white lysozyme `P00698`, human lysozyme `P61626`, and 13 additional scaffolds) under realistic food-processing stress regimes:
- **`M0_Buffer`**: neutral laboratory buffer (pH 5.5–8.0, $T < 55\ ^\circ\mathrm{C}$)
- **`M1_AcidJuice`**: acidic fruit/fermented beverage regime (pH $\le 4.5$, explicit 0.15 M lactic acid/lactate)
- **`M1b_MildAcid`**: mildly acidic regime ($4.5 < \mathrm{pH} < 5.5$)
- **`M4_ColdPasteur`**: thermal pasteurization stress (65 °C, four conserved `CYX` disulfides in HEWL)
- **Scarce foodborne pathogens (`LOPO`)**: *Listeria monocytogenes*, *Bacillus cereus*, *Cronobacter sakazakii*, *Proteus mirabilis*, *Botrytis cinerea*, and *Aeromonas salmonicida*

---

## Verified Benchmark Summary (`F1`–`F8` + Causal Ablations)

| Track | Gate | Scope | Headline Verified Results |
| :--- | :---: | :--- | :--- |
| **F1** Curation & Zero-Leakage Splits | **Gate 1 `PASS`** | `26,294` ProteinGym DMS · `2,190` `FoodEnzy-DB v1.0` · `468` scaffolds · `10,379` GRAMPA MIC | Bidirectional connected-component `MMseqs2` (`S30/LOEO/LOMO/LOPO`): **0 cross-split leaks** above 30% ID |
| **F2** Tier-1 Static PLMs & `EvidGNN` | Complete | `ESM2-T30/T33`, `ESMC-600M`, `StabilityArc`, 5-fold `FEAB-EvidentialGNN` | Unseen-7 Layer A Consensus `0.6045`; Layer B macro $\rho$ decays `M0 0.6749 → M1 0.5133 → M4 0.3546`; `StabilityArc` drops to `0.0572` on 65 °C HEWL; `u_epi`–error $\rho = 0.3014$ (unified $N=2,190$) and `0.3011` (pure-$\Delta\Delta G$, $N=1,631$) |
| **F3** Tier-2 Few-Shot Role Decoupling | **Gate 2 `PASS`** | `MetaPrefix` (SBS-MAML+FOMAML on `ProtGPT2`) vs `GP_Prior` / `Ridge` / `Hybrid` | `MetaPrefix` generates **144 de novo tails** (`100% <40%` GRAMPA ID; `81.9%` surrogate oracle-active $\le 16\ \mu\mathrm{M}$); discriminative `GP_Prior` / `Hybrid` leads scarce-pathogen ranking ($\rho = 0.4352$, `AUPRC = 0.7325`) |
| **F4–F6** Explicit Matrix Physics & DFT | **Gate 3 `COND. GO`** | `340` muramidase rows (`155` Boltz-2 Holo/Apo, `340` iso-pH `PROPKA3`, `92` MD, `92` xTB, `27` ORCA) | 79-pair cross-enzyme acid–neutral shift $\rho = 0.3382$ ($p = 0.0023$; `6/8` sign-flips vs `0/8` PLMs); 6 T4L landmarks $\rho = 0.8857$ ($p = 0.0188$); `GFN2-xTB` vs `r2SCAN-3c//GFN2-xTB` $\rho = 0.4725$ ($p = 0.0128$), $r = 0.5356$, relative MAE `4.71 kcal/mol`; 3 ns HEWL 65 °C MD boundary $\rho = 0.0251$ |
| **F7** Fixed-Budget AgentBench & Ablations | **Gate 4 `PASS`** | `1,190` frozen replay entries · `72` primary runs (`A0–A3`) + `36` causal ablations | Uniform-weight `A3_FoodEnzyAgent` reaches highest Functional `NDCG@10` (**`0.8629`**) & `Hit@10` (`0.4833`), **`0.0%`** Dead-Catalyst & NAC-Fail FPR@10 (vs `40–60%`), **`100.0%`** schema valid (`12,516/12,516`), **`0.0%`** hallucination (`3,961/3,961`), lower cost (`6.853` vs `7.341` GPU-h for `A2`) |
| **F8** Case Studies & Rigid Linker Test | Complete | Case 1 (T4L acid), Case 2 (HEWL 65 °C Top-5), Case 3 (`GSGSG` vs `(EAAAK)3` chimeras), `OpenMM 8.2` | Case 2 recovers 5/5 monotonic stabilizers & vetoes 6/6 `E35` traps; Case 3 MSA-backed Holo co-folding (`GSGSG` & `(EAAAK)3`) yields `0/6` NAC passes (`d_acid_O = 10.57–20.46 Å`) despite high `ipTM` (`0.75–0.94`), confirming explicit NAC distance gating is essential; portable `OpenMM 8.2 CUDA` validated (`890.7 ns/day`) |

---

## Repository Layout

```text
FoodEnzy-AgentBench/
├── data/
│   ├── curated/                  # 4 frozen Parquet benchmark tables (Layer A/B/C + 468 scaffolds)
│   └── splits/                   # 4 zero-leakage MMseqs2 connected-component splits (S30/LOEO/LOMO/LOPO)
├── results/
│   ├── replay_cache/             # Frozen 1,190-entry tool-replay cache (index.parquet)
│   ├── f1_curation/              # Gate 1 zero-leakage audit JSON
│   ├── f2_tier1/                 # Tier-1 PLM & 5-fold FEAB-EvidentialGNN out-of-fold predictions
│   ├── f3_tier2/                 # Tier-2 LOPO/LOMO curves & 144 audited de novo MetaPrefix tails
│   ├── pilot_gate3/              # Phase 4 30-pair pilot physics & 12-complex ORCA calibration
│   ├── f4_f6_full/               # 340-record master table, 92 MD/xTB, & 27 ORCA r2SCAN-3c//GFN2-xTB results
│   ├── f7_agent/                 # 72 deterministic agent traces (B1/B2/B3), Gate 4 audit, & 36-run A3 ablations
│   └── f8_showcase/              # Cases 1–3, 3-replicate MD checks, GSGSG & (EAAAK)3 Holo chimera audits, OpenMM repro
├── src/foodenzy_bench/           # Core path resolver, JSON tool-envelope contracts, & budget ledger
├── scripts/                      # End-to-end F1–F8 pipeline, verification, causal ablation, & figure scripts
├── tests/                        # Automated invariant, contract, cryptographic SHA-256, & Gate 4 test suite
├── configs/                      # Resolved benchmark configuration & HPC schema
├── spec/                         # Benchmark specification & tool contracts
├── docs/                         # Phase reports (0–7), Gate summary, & SHA-256 release manifests
├── LICENSE                       # MIT License (code)
├── DATA_LICENSE                  # CC-BY-4.0 License (datasets & replay cache)
└── CITATION.cff                  # Machine-readable citation metadata (GitHub & Zenodo)
```

---

## Quick Verification & Offline Reproduction (No GPU Required)

All frozen dataset invariants, zero-leakage split checks, `F7` AgentBench metrics (`72` runs), `A3` causal ablations (`36` runs), and zero-hallucination evidence claims (`3,961/3,961`) run offline in seconds on any CPU machine:

```bash
# 1. Install minimal offline dependencies
pip install -r requirements.txt

# 2. Run the full automated invariant, contract, and Gate 4 verification suite (8/8 tests)
pytest tests/ -v

# 3. Independently re-verify all 72 F7 AgentBench runs and zero-hallucination rationale claims
python scripts/verify_metrics_from_predictions.py
python scripts/audit_agent_claims.py

# 4. Re-run the exact 36-run A3 causal ablation + paired 6-task bootstrap + pure-ddG EvidGNN audit
python scripts/08c_exact_a3_ablation.py

# 5. Verify SHA-256 integrity of release deliverables
shasum -a 256 -c docs/release_sha256_manifest.txt

# 6. Optional: Portable license-free OpenMM 8.2 CUDA explicit-solvent MD check (requires GPU + OpenMM 8)
python scripts/07b_openmm_portable_repro_smoke.py
```

---

## Transparent `NOT_RUN` Disclosures

Four planned external baselines are explicitly logged as `NOT_RUN` with zero fabricated entries (`results/f7_agent/not_run_manifest.json`):
1. **`hyplm_flash`**: requires `flash-attn` (unavailable in the offline CUDA build); substituted with `ESM2-T33` (650M) and `ESMC-600M`.
2. **`guesser_pretrained_madrax`**: blocked by unavailable external Bitbucket dependency `madrax==0.0.5`; replaced by 5-fold `cluster_30`-CV `FEAB-EvidentialGNN`.
3. **`esm_if1`**: inverse-folding weights not bundled offline; structural gating supplied by `Boltz-2.2.1` and `PROPKA3`.
4. **`A1_PureLLM_LocalHF`**: no ~15 GB instruction-tuned LLM checkpoint cached offline, and commercial external APIs were barred to guarantee deterministic offline auditability.

---

## Authors, Funding & Citation

**Authors:** Zhicheng Zhou, Xinhuizi Hong, Junhao Wu, Zhaojun Wang, Maomao Zeng, Zhiyong He, Jie Chen, and Qiuming Chen* (`chenqm@jiangnan.edu.cn`)

**Funding:** National Key Research and Development Program of China (`2022YFF1100204`) and 2025 Independent Research Project of the State Key Laboratory of Food Science and Resources (`SKLF-ZZB-202515`).

**Licensing:** Source code is released under the [MIT License](LICENSE); curated datasets, splits, replay cache, and benchmark summaries are released under [CC-BY-4.0](DATA_LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.
