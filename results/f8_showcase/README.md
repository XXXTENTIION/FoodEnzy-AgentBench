# Task Card — Phase 7 (Track F8: 3-Target Food-Enzyme Showcase & OSS Portability Release)

- **Date**: 2026-12-19
- **Scope**:
  - Case 1 (`M1_AcidJuice`, pH 2.0–3.5): T4 Endolysin (`P00720`) frozen `A3_FoodEnzyAgent` Top-5 & negative-control / pocket-collapse vetos
  - Case 2 (`M4_ColdPasteur`, 65 °C, pH 6.4): HEWL E1105 (`P00698`) frozen `A3_FoodEnzyAgent` Top-5 (`5/5` stabilizing `+4.70` to `+1.00 °C`, 4/4 `CYX` disulfides, `A31L` ORCA `39.80 kcal/mol`) + `6/6` `E35A/E35H/E35Q` dead-catalyst vetos
  - Case 3 (Scarce foodborne pathogens `L. monocytogenes`, `B. cereus`, `C. sakazakii`): `6` de novo `MetaPrefix` amphipathic tails (`pLDDT` up to `95.0` on `GEN_C_sakazakii_05`, `100% <40% id` novelty, oracle MIC `0.86–5.77 μM`) + `3` `iOMP–GSGSG–MetaPrefix` chimeras validated offline via `Boltz-2.2.1` + `PROPKA3` (honestly disclosing that full-length natural endolysin domains require MSA rather than `msa: empty`)
  - Portable `OpenMM 8.2 CUDA` 10-ps explicit-solvent smoke test (`34,841` atoms, `0.97s` = `890.7 ns/day`, zero Amber license needed)

## Slurm Job Ledger (`sacct`)
- `20003` (`feab-07-f8oss`, `ncugpu-g1`, `FAILED 1:0`, `46s`): `07b_openmm_portable_repro_smoke.py` looked for `P00720.pdb` instead of hashed `ea7f51ffbb3c5f68_P00720.pdb` in `wt_structures_manifest.json`. Preserved untouched.
- `20004` (`feab-07-f8oss`, `ncugpu-g1`, `COMPLETED 0:0`, `54s`, MaxRSS `3.55 GB`): Clean full execution of `07a_run_f8_three_target_showcase.py` (`45.23s`) + `07b_openmm_portable_repro_smoke.py` (`7.19s`, `PASS`).
