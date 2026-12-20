# Task Card — Phase 0: Infrastructure, Isolated `foodenzy_phys` Env & Gate 0 Preflight

- **Task**: Initialize `/public/home/zhouzc/projects/FoodEnzy-AgentBench`, build user-approved isolated `/public/home/zhouzc/.conda/envs/foodenzy_phys`, fetch third-party code/weights, and execute Gate 0 GPU + CPU preflight & 1 ns dual-engine parity check.
- **Mode**: `WRITE` (user-authorized 2026-12-18 14:12 CST)
- **Allowed Write Paths**:
  - `/public/home/zhouzc/projects/FoodEnzy-AgentBench/`
  - `/public/home/zhouzc/.conda/envs/foodenzy_phys`
  - `/public/home/zhouzc/.cache/huggingface/hub/` (new model weights only; read-only reuse of existing caches)
- **Forbidden Write Paths**:
  - `/public/home/zhouzc/anti`
  - `/public/home/zhouzc/projects/FoodLysinMine-Synergy`
  - `/public/software/anaconda3/envs/*` and `/public/home/zhouzc/.conda/envs/foodlysinmine_*`
- **Acceptance Criteria**:
  1. All Slurm jobs reach `sacct State=COMPLETED` and `ExitCode=0:0`.
  2. `configs/runtime_resolved.json` records verified paths, versions, fallback paths, and `preflight_status == "PASS"`.
  3. Unit tests (`tests/test_config_and_contracts.py`) pass.
  4. `docs/phase0_preflight_report.md` and `docs/phase0_downloads_manifest.tsv` record all `job_id`, timings, SHA-256, and caveats / `NOT_RUN` items honestly.
- **Owner**: Antigravity (Orchestrator)
- **Started**: 2026-12-18 14:13 CST
- **Slurm Jobs**:
  - (to be populated immediately upon `sbatch`)
  - `19854` (`feab-00a-physenv`, `ncucpu-c6`): `FAILED (1:0, 00:00:17)` — compute node has no outbound internet. Logs preserved. Switched env creation to polite low-concurrency USTC direct fetch on `ncu-master`.
  - `19855` (`feab-00b-fetch`, `ncucpu-c6`): `FAILED (2:0, 00:00:00)` — `BASH_SOURCE[0]` resolved to `/var/spool/slurmd`. Logs preserved. Fixed all Slurm scripts to use `SLURM_SUBMIT_DIR` and moved asset fetch to `ncu-master` (offline compute nodes).
  - `19856` (`feab-00d-cpupre`, `ncucpu`): submitted 2026-12-18T14:42:20+08:00
  - `19857` (`feab-00d-cpupre`, `ncucpu`): submitted 2026-12-18T14:44:44+08:00 after fixing ORCA binary path
  - `19858` (`feab-00c-gpupre`, `ncugpu`): submitted 2026-12-18T15:14:33+08:00
- **Final Verified Slurm Outcomes**:
  - `19856` (`feab-00d-cpupre`, `ncucpu-c6`): `COMPLETED (0:0, 00:00:13)` — `xtb` + `foodenzy_phys` + `bio_cli` PASS; `orca` marked `NOT_RUN` due to initial `bin/orca` path mismatch.
  - `19857` (`feab-00d-cpupre`, `ncucpu-c6`): `COMPLETED (0:0, 00:00:21)` — all CPU checks PASS (`GFN2-xTB` 0.24 s, `ORCA 5.0.4 r2SCAN-3c` 11.57 s).
  - `19858` (`feab-00c-gpupre`, `ncugpu-g1`): `COMPLETED (0:0, 00:00:22)` — all GPU checks PASS (`RTX 4090`, `ESM-Ezy` PyG, `ProtGPT2` MetaPrefix 1.55 GB VRAM, `Boltz-2.2.1`, `Amber24 pmemd.cuda_SPFP` 1.22 s, `OpenMM 8.2 CUDA` 3.15 s).
- **Phase 0 Final Status**: **`PASS`** (2026-12-18 CST)
