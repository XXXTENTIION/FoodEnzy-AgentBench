# Phase 2（Track F2）— Tier-1 零样本初筛、稳定性先验与不确定性门控评测报告

- **生成时间**：2026-12-18T16:09:27
- **机器可读指标真源**：`results/f2_tier1/f2_verified_metrics.json`
- **预测真源**：`results/f2_tier1/predictions_layer_a_f2.parquet`（26,294 条）、`results/f2_tier1/predictions_layer_b_f2.parquet`（2,190 条）

## 1. Layer A（ProteinGym v1.1 10 组酶学/食源菌 DMS）横向评测

| 模型 | 全部 10 组均 Spearman (95% CI) | **外部未见 7 组均 Spearman (95% CI)** | 外部未见 7 组均 NDCG@10 | RTX 4090 吞吐 (res/s) |
| :--- | :---: | :---: | :---: | :---: |
| `ESM2-T30 (150M)` | 0.4844 [0.3658, 0.5823] | 0.4955 [0.3399, 0.6151] | 0.6194 | 77,411.1 |
| `ESM2-T33 (650M)` | 0.5430 [0.4018, 0.6554] | 0.5555 [0.3686, 0.6958] | 0.6599 | 43,013.9 |
| `ESMC-600M` | 0.5483 [0.4182, 0.6561] | 0.5658 [0.3958, 0.6941] | 0.6947 | 73,102.4 |
| `StabilityArc`（官方 RoPE） | 0.5915 [0.4448, 0.73] *(含3个训练集蛋白)* | **0.4623** [0.3616, 0.5514] | 0.7203 | 共享 `ESMC-600M` |
| `Tier1_Consensus_All` | **0.6399** [0.5239, 0.7377] | **0.6045** [0.4583, 0.7301] | **0.7119** | — |

## 2. Layer B（`FoodEnzy-DB v1.0` 跨基质实测突变：100% 抗菌内溶素/溶菌酶未见外推）

| 食品基质 | 记录数 | `ESM2-T33` (Macro ρ) | `ESMC-600M` (Macro ρ) | `StabilityArc` (Macro ρ) | `Tier1_Consensus` (Macro ρ) | `FEAB-EvidentialGNN` (CV Macro ρ) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Buffer` | 1002 | 0.5559 | 0.5944 | **0.5886** | 0.6749 | **0.6113** |
| `M1_AcidJuice` | 423 | 0.4482 | 0.4871 | **0.4394** | 0.5133 | **0.4607** |
| `M1b_MildAcid` | 220 | 0.3925 | 0.3565 | **0.6380** | 0.5699 | **0.4917** |
| `M4_ColdPasteur` | 545 | 0.3229 | 0.3349 | **0.2981** | 0.3546 | **0.2971** |

### 核心抗菌酶跨基质细拆（T4 噬菌体内溶素 `P00720` / 鸡蛋清溶菌酶 `P00698` / 人溶菌酶 `P61626`，均 100% 未见于 `StabilityArc` 训练集）
```json
{
  "T4_Endolysin": {
    "M0_Buffer": {
      "n": 116,
      "median_pH": 6.7,
      "esm2_t30_llr": 0.39,
      "esm2_t33_llr": 0.4246,
      "esmc_600m_llr": 0.499,
      "stabilityarc_score": 0.7473,
      "tier1_consensus_seq_only": 0.4925,
      "tier1_consensus_all": 0.6466,
      "evidgnn_pred_ddg": 0.6871
    },
    "M1_AcidJuice": {
      "n": 238,
      "median_pH": 3.0,
      "esm2_t30_llr": 0.4177,
      "esm2_t33_llr": 0.573,
      "esmc_600m_llr": 0.5574,
      "stabilityarc_score": 0.6478,
      "tier1_consensus_seq_only": 0.5966,
      "tier1_consensus_all": 0.7029,
      "evidgnn_pred_ddg": 0.5184
    },
    "M1b_MildAcid": {
      "n": 158,
      "median_pH": 5.4,
      "esm2_t30_llr": 0.339,
      "esm2_t33_llr": 0.2828,
      "esmc_600m_llr": 0.233,
      "stabilityarc_score": 0.6703,
      "tier1_consensus_seq_only": 0.2738,
      "tier1_consensus_all": 0.495,
      "evidgnn_pred_ddg": 0.3846
    },
    "M4_ColdPasteur": {
      "n": 75,
      "median_pH": 6.5,
      "esm2_t30_llr": 0.5494,
      "esm2_t33_llr": 0.4497,
      "esmc_600m_llr": 0.5699,
      "stabilityarc_score": 0.7973,
      "tier1_consensus_seq_only": 0.5457,
      "tier1_consensus_all": 0.6775,
      "evidgnn_pred_ddg": 0.7438
    }
  },
  "HEWL_E1105": {
    "M0_Buffer": {
      "n": 54,
      "median_pH": 6.4,
      "esm2_t30_llr": 0.6587,
      "esm2_t33_llr": 0.7258,
      "esmc_600m_llr": 0.6945,
      "stabilityarc_score": 0.3698,
      "tier1_consensus_seq_only": 0.7239,
      "tier1_consensus_all": 0.7365,
      "evidgnn_pred_ddg": 0.5723
    },
    "M1b_MildAcid": {
      "n": 15,
      "median_pH": 5.5,
      "esm2_t30_llr": 0.1787,
      "esm2_t33_llr": 0.3217,
      "esmc_600m_llr": 0.2091,
      "stabilityarc_score": 0.5094,
      "tier1_consensus_seq_only": 0.2556,
      "tier1_consensus_all": 0.538,
      "evidgnn_pred_ddg": 0.538
    },
    "M4_ColdPasteur": {
      "n": 36,
      "median_pH": 6.4,
      "esm2_t30_llr": 0.5935,
      "esm2_t33_llr": 0.7211,
      "esmc_600m_llr": 0.7273,
      "stabilityarc_score": 0.0572,
      "tier1_consensus_seq_only": 0.7524,
      "tier1_consensus_all": 0.6328,
      "evidgnn_pred_ddg": 0.5121
    }
  },
  "Human_Lysozyme": {
    "M0_Buffer": {
      "n": 48,
      "median_pH": 7.0,
      "esm2_t30_llr": 0.6867,
      "esm2_t33_llr": 0.7108,
      "esmc_600m_llr": 0.683,
      "stabilityarc_score": 0.5215,
      "tier1_consensus_seq_only": 0.7166,
      "tier1_consensus_all": 0.7454,
      "evidgnn_pred_ddg": 0.65
    },
    "M1_AcidJuice": {
      "n": 135,
      "median_pH": 2.7,
      "esm2_t30_llr": 0.5759,
      "esm2_t33_llr": 0.5118,
      "esmc_600m_llr": 0.441,
      "stabilityarc_score": 0.3796,
      "tier1_consensus_seq_only": 0.4905,
      "tier1_consensus_all": 0.5255,
      "evidgnn_pred_ddg": 0.566
    }
  }
}
```

## 3. 不确定性量化、高风险剪枝与静态模型基质域偏移诊断
- **`FEAB-EvidentialGNN` 认知不确定性 $u_{\text{epi}}$ 与预测绝对误差相关性**：Spearman $\rho = 0.3014$ ($p = 3.18e-47$)
- **跨模态认知分歧（`ESM2-T33` vs `ESMC-600M` vs `StabilityArc`）与误差相关性**：Spearman $\rho = 0.0278$ ($p = 1.94e-01$)
- **Top-30% 高认知不确定性剪枝降假阳性（FPR 相对降幅）**：
  - 对 `FEAB-EvidentialGNN` 预测稳定化变体剪枝：FPR `0.6586` → `0.6515`（相对降幅 **1.1%**）
  - 对 `StabilityArc` 预测稳定化变体剪枝：FPR `0.6557` → `0.6523`（相对降幅 **0.5%**）
- **173 个酸/中性同位点配对突变体域偏移诊断**：实测 `M1_AcidJuice` (`pH <= 4.5`) 与中性 `M0/M4` 的方向翻转率达 **8.1%**（14/173 个突变体在酸性与中性下稳定/失稳符号反转！），而纯序列静态模型在两个基质下输出差值恒为 `0.0`，从实证上确立了 Phase 4–5 显式食品基质 MD + `PROPKA3` + `GFN2-xTB` 物理层的不可替代性。

## 4. `NOT_RUN` 与方法学 Caveat（如实披露）
- `hyplm_flash`：NOT_RUN: requires flash-attn (not installed in ESM-Ezy/foodlysinmine_ml); Path C fallback active using cached ESM2-T33 (650M) + ESMC-600M
- `guesser_pretrained_madrax`：NOT_RUN: requires external Bitbucket dependency madrax==0.0.5; replaced with zero-leakage cluster_30-CV PyG FEAB-EvidentialGNN (Normal-Inverse-Gamma)
- `esm_if1`：NOT_RUN: fair-esm (Py3.11 foodlysinmine_ml) and torch_geometric (Py3.10 ESM-Ezy) reside in separate read-only envs
- `StabilityArc` 官方发布权重在 ProteinGym 66 个稳定性蛋白上训练过（含本基准中的 `ESTA_BACSU`、`VG08_BPP22`、`VRPI_BPT7`）；本报告已将 `external_unseen_7_dms` 与 `FoodEnzy-DB v1.0` 外部未见蛋白单独核算，绝不混报。
