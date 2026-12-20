# Task Card — Phase 6 (Track F7: Fixed-Budget AgentBench & Gate 4 Zero-Hallucination Audit)

- **Date**: 2026-12-19
- **Gate 4 Verdict**: **`PASS`** (`docs/foodenzy_agentbench_gate_report.md`, `results/f7_agent/gate4_summary.json`)
- **Mode**: Strict `READ-ONLY` over frozen `data/curated/`, `data/splits/`, and `results/replay_cache/index.parquet` (`1,190` entries, `chmod 444`).
- **Scope**: `4` verified policies (`A0_SeqPLM`, `A1_StabilityArc_Only`, `A2_StaticPipe`, `A3_FoodEnzyAgent`) × `6` food-enzyme tasks × `3` budget tiers (`B1_Low_1x`, `B2_Med_2x`, `B3_High_4x`) = `72` full runs. `A1_PureLLM_LocalHF` recorded honestly as `NOT_RUN` (no local instruction LLM weights cached offline on `codex-linux`).

## Slurm Job Ledger (`sacct`)
- `20000` (`feab-06-gate4`, `ncucpu-c6`, `COMPLETED 0:0`, `9s`): First audit pass caught asymmetric `if is_acid:` PROPKA addition in `A3_FoodEnzyAgent` that dropped `M0` baseline on `T5` paired shifts (`Gate 4 FAIL`). Preserved untouched.
- `20002` (`feab-06-gate4`, `ncucpu-c6`, `COMPLETED 0:0`, `9s`): Symmetric cross-matrix PROPKA scoring restored `T5` paired-shift scaling (`0.3462`, `5/8` sign-flips) while maintaining `0.0%` Dead-Catalyst FPR@10, `0.0%` NAC-Fail FPR@10, highest Functional NDCG@10 (`0.8629`), `100.0%` schema validity (`12,516/12,516`), `0.0%` hallucination (`3,961/3,961` claims verified), `0` budget violations, and independent metric re-verification diff `4.98e-07` → **`Gate 4 PASS`**.
