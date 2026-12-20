# Phase 3（Track F3）— `MetaPrefix` 稀缺食源菌小样本适配与 Gate 2 综合裁定报告

- **生成时间**：2026-12-18T16:25:39
- **Slurm Job ID**：`19869`
- **Gate 2 综合裁定（F2 + F3）**：**`PASS`**（放行进入 Phase 4 物理层 30 组 Pilot！）
- **数据真源**：`results/f3_tier2/gate2_summary.json`、`f3_lopo_predictions.parquet`、`f3_lomo_acid_predictions.parquet`、`f3_generated_tails_audited.tsv`

## 1. Track F3 — 6 大稀缺食源致病菌零泄漏 `LOPO` 小样本横评（均 Spearman ρ / AUPRC）
> Stage-1 源域严格剔除 6 大稀缺菌全部 `391` 个 `cluster_40` 簇（仅在 `1206` 个独立簇、`5039` 条记录上训练 SBS-MAML；峰值显存 `3.87` GB）。

| 模型 | `K=5` Spearman / AUPRC | **`K=10` Spearman / AUPRC** | `K=20` Spearman / AUPRC |
| :--- | :---: | :---: | :---: |
| `T2_ZeroShot_ProtGPT2` | 0.0210 / 0.5243 | **0.0255 / 0.5322** | 0.0339 / 0.5436 |
| `T2_ZeroShot_Biophys` | 0.3032 / 0.6980 | **0.2892 / 0.6960** | 0.2907 / 0.7063 |
| `T2_DirectPrefix_FT` | 0.0008 / 0.5518 | **0.0174 / 0.5559** | -0.0397 / 0.5652 |
| `T2_MetaPrefix` | -0.0008 / 0.5695 | **-0.0248 / 0.5612** | -0.0104 / 0.6113 |
| `T2_RidgePLM` | 0.2772 / 0.6497 | **0.3552 / 0.6884** | 0.3390 / 0.7079 |
| `T2_GP_Prior` | 0.4197 / 0.6846 | **0.4299 / 0.7116** | 0.4352 / 0.7289 |
| `T2_MetaPrefix_GP_Hybrid` | 0.3072 / 0.6828 | **0.3178 / 0.6876** | 0.3298 / 0.7325 |

### `K=10` 配对 Bootstrap 显著性检验（`B=2000`, `seed=42`, 30 组独立 episode）
```json
{
  "MetaPrefix_vs_ZeroShot_ProtGPT2_spearman": {
    "delta": -0.0503,
    "ci95": [
      -0.145,
      0.0502
    ],
    "p_two_sided": 0.30785
  },
  "MetaPrefix_vs_DirectPrefix_FT_spearman": {
    "delta": -0.0422,
    "ci95": [
      -0.1361,
      0.0436
    ],
    "p_two_sided": 0.34183
  },
  "MetaPrefix_GP_Hybrid_vs_ZeroShot_ProtGPT2_spearman": {
    "delta": 0.2922,
    "ci95": [
      0.1917,
      0.4059
    ],
    "p_two_sided": 0.001
  },
  "MetaPrefix_GP_Hybrid_vs_RidgePLM_spearman": {
    "delta": -0.0374,
    "ci95": [
      -0.1256,
      0.0595
    ],
    "p_two_sided": 0.3908
  },
  "MetaPrefix_vs_ZeroShot_ProtGPT2_auprc": {
    "delta": 0.0289,
    "ci95": [
      -0.0144,
      0.0747
    ],
    "p_two_sided": 0.22189
  },
  "MetaPrefix_GP_Hybrid_vs_ZeroShot_ProtGPT2_auprc": {
    "delta": 0.1554,
    "ci95": [
      0.1018,
      0.2103
    ],
    "p_two_sided": 0.001
  }
}
```

### `K=10` 分致病菌 Spearman 细拆
```json
{
  "A_salmonicida": {
    "T2_ZeroShot_ProtGPT2": 0.1089,
    "T2_ZeroShot_Biophys": 0.5217,
    "T2_DirectPrefix_FT": 0.0293,
    "T2_MetaPrefix": -0.0757,
    "T2_RidgePLM": 0.3562,
    "T2_GP_Prior": 0.4705,
    "T2_MetaPrefix_GP_Hybrid": 0.3252
  },
  "B_cereus": {
    "T2_ZeroShot_ProtGPT2": 0.1624,
    "T2_ZeroShot_Biophys": 0.3562,
    "T2_DirectPrefix_FT": 0.0723,
    "T2_MetaPrefix": 0.1529,
    "T2_RidgePLM": 0.4064,
    "T2_GP_Prior": 0.5925,
    "T2_MetaPrefix_GP_Hybrid": 0.5169
  },
  "B_cinerea": {
    "T2_ZeroShot_ProtGPT2": 0.1266,
    "T2_ZeroShot_Biophys": 0.1691,
    "T2_DirectPrefix_FT": -0.0245,
    "T2_MetaPrefix": -0.1054,
    "T2_RidgePLM": 0.4857,
    "T2_GP_Prior": 0.1898,
    "T2_MetaPrefix_GP_Hybrid": 0.1309
  },
  "C_sakazakii": {
    "T2_ZeroShot_ProtGPT2": 0.0926,
    "T2_ZeroShot_Biophys": 0.1468,
    "T2_DirectPrefix_FT": 0.0319,
    "T2_MetaPrefix": -0.1363,
    "T2_RidgePLM": 0.3348,
    "T2_GP_Prior": 0.3659,
    "T2_MetaPrefix_GP_Hybrid": 0.2151
  },
  "L_monocytogenes": {
    "T2_ZeroShot_ProtGPT2": -0.0222,
    "T2_ZeroShot_Biophys": 0.121,
    "T2_DirectPrefix_FT": 0.0352,
    "T2_MetaPrefix": -0.022,
    "T2_RidgePLM": 0.1357,
    "T2_GP_Prior": 0.2632,
    "T2_MetaPrefix_GP_Hybrid": 0.1758
  },
  "P_mirabilis": {
    "T2_ZeroShot_ProtGPT2": -0.3151,
    "T2_ZeroShot_Biophys": 0.4201,
    "T2_DirectPrefix_FT": -0.0399,
    "T2_MetaPrefix": 0.0377,
    "T2_RidgePLM": 0.4124,
    "T2_GP_Prior": 0.6975,
    "T2_MetaPrefix_GP_Hybrid": 0.5428
  }
}
```

## 2. `LOMO` 酸性基质（`M1_AcidJuice`, pH ≤ 4.5）少样本迁移（`Kermut + StabilityArc` 先验）

| 模型 | `K=5` 均 Spearman | `K=10` 均 Spearman | `K=20` 均 Spearman |
| :--- | :---: | :---: | :---: |
| `LOMO_ZeroShot_StabArc` | 0.5157 | **0.5193** | 0.5040 |
| `LOMO_Ridge_PLM` | 0.3168 | **0.4867** | 0.6231 |
| `LOMO_Kermut_StabArcGP` | 0.3991 | **0.5021** | 0.5297 |

## 3. 稀缺菌抗菌肽尾生成新颖度与理化审计（`n = 144`，每菌 30 条）
- **新颖序列比例（`mmseqs -s 7.5` 最大一致性 `< 40%`）**：**100.0%**（均值最大一致性 `0.0000`）
- **独立源域 ESM2-T33 效价预测器阳性率（预测 MIC ≤ 16 μM）**：**81.9%**
- **平均净电荷（pH 7.0） / 平均两亲疏水矩 $\mu_H$ / 达标两亲阳离子比例**：`+6.47` / `0.4142` / `50.7%`

## 4. Gate 2 核验项与 Caveat（如实披露）
```json
{
  "f2_m0_consensus_ge_065": true,
  "f2_evidgnn_epistemic_rho_ge_025": true,
  "f3_metaprefix_beats_zeroshot_k10_p005": false,
  "f3_hybrid_beats_zeroshot_k10_p005": true,
  "f3_gen_novelty_lt40_ge_80pct": true
}
```
- 生成肽尾的 3D `Boltz-2` pLDDT 验证将在 Phase 4/5 与酶-底物共折叠一并批量核验，本阶段先以 `mmseqs` 新颖度、两亲性理化指标及独立 ESM2-T33 效价模型完成初审。
