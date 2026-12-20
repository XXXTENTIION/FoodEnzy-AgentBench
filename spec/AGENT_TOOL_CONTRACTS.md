# FoodEnzy-AgentBench — 智能体工具契约、预算账本与零幻觉审计规范（Agent Tool Contracts v1.0）

> **用途**：定义 `FoodEnzy-AgentBench`（`F7` 智能体横评与 `F8` 精筛平台）中全部 7 个核心工具的**确定性 JSON 输入/输出契约**、**固定算力预算账本（Budget Ledger）**、**回放缓存键规范**以及**零幻觉证据链验证规则**，确保 `A0`–`A3` 在完全一致、可审计、可离线复现的沙盒中运行。

---

## 1. 通用工具信封规范（Universal Envelope & Status Taxonomy）

所有工具均通过受控 Python/CLI 适配器执行，严禁智能体自行拼接不受控的裸 Shell 命令绕过 Slurm 或预算账本。

### 1.1 标准输出信封（所有工具必须返回）
```json
{
  "tool_name": "tool_matrix_md_sim",
  "tool_version": "1.0.0",
  "call_id": "feab_call_20261218_0042",
  "cache_key": "sha256:9f3a...c210",
  "cache_hit": false,
  "status": "OK",
  "not_run_reason": null,
  "execution_backend": {
    "engine": "amber24_pmemd_cuda",
    "slurm_job_id": "20114",
    "partition": "ncugpu",
    "sacct_state": "COMPLETED",
    "sacct_exit_code": "0:0",
    "wall_seconds": 3412.5,
    "gpu_hours_charged": 0.948,
    "cpu_hours_charged": 0.0
  },
  "provenance": {
    "artifact_paths": [
      "data/md_trajectories/LysGPK_R62K_M1_AcidJuice/stripped_6A.xtc",
      "results/f5_md/LysGPK_R62K_M1_AcidJuice_metrics.json"
    ],
    "artifact_sha256": {
      "results/f5_md/LysGPK_R62K_M1_AcidJuice_metrics.json": "sha256:ab12...ef89"
    }
  },
  "payload": {},
  "warnings": []
}
```

### 1.2 强约束状态枚举（杜绝伪造输出）
- `OK`：执行成功（如为 Slurm 作业，必经 `sacct == COMPLETED` 且 `ExitCode == 0:0`），且输出通过无 `NaN/Inf` 与物理守恒断言；
- `NOT_RUN`：依赖工具未安装（例如 `foodenzy_phys` 尚未获用户批准）或被显式跳过，**`not_run_reason` 必填且 `payload` 必须为 `null`**，严禁填充默认 0 或估计值；
- `BUDGET_EXCEEDED`：该调用超出 `budget_ledger.json` 剩余额度，工具适配器硬拒绝；
- `PHYSICS_REJECTED`：物理前检查失败（如 Boltz-2 未形成催化口袋、`PROPKA3` 判定催化核心酸碱完全失效、或 QM 簇电荷/自旋校验异常），须返回结构化失败原因而非强算垃圾数值；
- `FAILED`：运行崩溃（超时/OOM/SCF 不收敛），保留原始错误日志路径并禁止将残余文件记为有效结果。

---

## 2. 七大核心工具接口契约（Tool 1 – Tool 7）

### Tool 1：`tool_triage_plm_stability`（Tier-1 快速零样本 + 稳定性先验）
- **后端**：`ncugpu-g1`（`HyPLM-Flash` / `ESMC-600M` / `StabilityArc`）+ `ncucpu`（pI、$\mu_H$、`R/(K+R)`）
- **输入**：`{ "enzyme_id", "wt_sequence", "candidates": [{"variant_id", "mutation_str", "sequence"}], "target_matrix_id", "models": ["hyplm_flash", "stability_arc", "esm_if1"] }`
- **输出 `payload`**：按 `variant_id` 返回 `hyplm_delta_llr`, `stability_arc_ddg`, `esm_if1_delta_ll`, `pi_margin_vs_matrix_ph`, `terminal_muH`, `arg_ratio`, `tier1_rank`。

### Tool 2：`tool_guesser_uncertainty`（Tier-1 证据 GNN $\Delta\Delta G$ 与不确定性量化）
- **后端**：`ncugpu-g1`（`ESM-Ezy` PyG 2.7.0 + `third_party/guesser`）
- **输入**：`{ "enzyme_id", "wt_structure_path", "mutations": [{"variant_id", "mutation_str"}], "prune_quantile": 0.70 }`
- **输出 `payload`**：`ddg_pred`, `epistemic_uncertainty`, `aleatoric_uncertainty`, `high_uncertainty_flag`, `top_3d_risk_residues`（映射至 3D 局部包埋深度/空腔/电荷埋藏归因）。

### Tool 3：`tool_metaprefix_adapt`（Tier-2 稀缺菌/极端基质双阶段元学习适配）
- **后端**：`ncugpu-g1`（`ProtGPT2` + `MetaPrefix` SBS-MAML 预训练权重 + Stage-2 FOMAML）
- **输入**：
  ```json
  {
    "task_id": "LOPO_L_monocytogenes_K10",
    "mode": "score_variants | generate_tails",
    "support_set": [{"sequence": "...", "label": 1, "assay_value": 4.0}],
    "query_candidates": [{"variant_id": "...", "sequence": "..."}],
    "inner_steps": 5,
    "seed": 42
  }
  ```
- **输出 `payload`**：
  - `mode == "score_variants"`：每条候选的 `adapted_delta_logp`, `zero_shot_delta_logp`, `fewshot_rank`；
  - `mode == "generate_tails"`：生成候选列表，附 `max_id_to_support`（要求 `< 0.40`）、`net_charge`、`muH` 与结构验证待办标记。

### Tool 4：`tool_boltz2_cofold`（Tier-3A Boltz-2 v2.2.1 Holo vs Apo 全原子共折叠）
- **后端**：`ncugpu-g1`（封装调用 `/public/home/zhouzc/bin/boltz2-slurm-job.sh`，单批上限 20 对）
- **输入**：`{ "enzyme_id", "variant_id", "sequence", "canonical_substrate_id", "cofactor_ions": [], "run_apo": true, "catalytic_residues": {"nu": "E11", "acid": "D20"} }`
- **输出 `payload`**：
  - `holo_cif_path`, `apo_cif_path`, `pTM`, `ipTM`, `ligand_pLDDT`, `boltz2_affinity_pred`, `boltz2_affinity_prob`;
  - `holo_vs_apo_pocket_rmsd_A`, `d_nu_scissile_A`, `d_acid_leaving_A`, `attack_angle_deg`, `nac_pass` (`bool`), `clash_count`。

### Tool 5：`tool_matrix_md_sim`（Tier-3B 显式食品基质溶液 MD + PROPKA3 + MM-GBSA）
- **后端**：`ncugpu-g1`（首选 `amber24` `pmemd.cuda_SPFP` + `packmol` + `PROPKA3`；便携可选 `OpenMM 8`）
- **输入**：`{ "enzyme_id", "variant_id", "holo_cif_path", "matrix_id": "M0_Buffer|M1_AcidJuice|M2_HighSalt|M3_DairyCa|M4_ColdPasteur|M5_Polyphenol", "production_ns": 15.0, "engine": "amber24 | openmm8" }`
- **输出 `payload`**：
  - `propka_catalytic_pka`: `{"E11": 5.4, "D20": 3.2}`, `catalytic_protonation_intact` (`bool`);
  - `nac_fraction` ($f_{\text{NAC}}$), `core_backbone_rmsd_A`, `catalytic_loop_rmsf_A`, `substrate_rmsd_A`;
  - `cosolvent_or_ca_intrusion_rate`, `active_cleft_sasa_A2`, `mmgbsa_dG_kcal_mol`, `mmgbsa_std`;
  - `xtb_snapshot_paths`（3–5 帧带完整近程溶剂壳层的 `.pdb` 快照，供 Tool 6 直接切割）。

### Tool 6：`tool_xtb_barrier_scan`（Tier-3C 催化中心截断簇 GFN2-xTB 能垒扫描）
- **后端**：`ncucpu`（`--exclude=ncucpu-c5`, 12 CPU, `/public/home/zhouzc/.conda/envs/foodenzy_phys/bin/xtb`；抽检校准调 `module load orca-5.0.4`）
- **输入**：`{ "enzyme_id", "variant_id", "matrix_id", "snapshot_paths": [...], "catalytic_mechanism": "glycosidase_retaining | glycosidase_inverting | amidase | lactonase", "reaction_coord_atoms": {...}, "run_orca_calib": false }`
- **输出 `payload`**：
  - `cluster_atom_count`, `total_charge`, `uhf`, `even_electron_check_passed` (`bool`);
  - `per_frame_barriers_kcal_mol`: `[18.4, 19.1, 17.9]`, `mean_barrier_xtb_kcal_mol`, `std_barrier_xtb`, `delta_delta_E_dagger_vs_wt_M0`;
  - `reaction_energy_dE_rxn`, `proton_transfer_completed` (`bool`), `orca_r2scan3c_barrier_kcal_mol`（若开启校准，否则 `null`）。

### Tool 7：`tool_audit_report`（终审与零幻觉证据链组装器）
- **后端**：`ncu-master` 轻量只读审计脚本（`< 5 s`）
- **功能**：汇总本任务 `budget_ledger.json` 与全部工具调用产物，强制校验智能体生成的最终候选榜单与机理陈述中，**每一个数值均可通过 `(call_id, json_key, artifact_sha256)` 精确溯源**；发现任何未绑定的“自由发挥数值”即判定 `HALLUCINATION_VIOLATION` 并计入 Gate 4 审计指标。

---

## 3. 固定预算账本与确定性回放机制（Budget Ledger & Replay Cache）

为确保 `F7` 中 `A0` / `A1` / `A2` / `A3` 的横评 **100% 公平、可重复且不重复烧卡**：
1. **确定性缓存键**：`cache_key = sha256(tool_name || tool_version || canonical_json(inputs))`。相同输入在回放模式下直接命中已验算结果，但**依然按真实首次执行的 `gpu_hours_charged` / `cpu_hours_charged` 扣除当前智能体的预算账本**，从而实现毫秒级多智能体策略消融同时严格保持真实算力预算公平！
2. **单任务硬预算账本（`results/f7_agent/<agent>/<task_id>/budget_ledger.json`）**：
   - `max_boltz2_calls = 20`
   - `max_md_15ns_runs = 15`
   - `max_xtb_scans = 15`
   - `max_gpu_hours = 20.0`、`max_cpu_hours = 6.0`
   - 任一配额耗尽后，工具适配器直接返回 `BUDGET_EXCEEDED`，智能体必须基于已有证据提交最终 Top-10 排序清单。
3. **证据引用强制语法**：智能体输出最终报告时，每条候选的定量指标须附带 `[ref: <call_id>:<field>]`，由 `scripts/audit_agent_claims.py` 自动比对容差 `< 1e-4`，保证 Gate 4 **无证据幻觉率 $= 0\%$**。
