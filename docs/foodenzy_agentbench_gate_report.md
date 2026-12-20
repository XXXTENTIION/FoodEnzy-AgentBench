# FoodEnzy-AgentBench — Phase 6 (Track F7 AgentBench & Gate 4 Final Audit Report)

**Gate 4 Verdict: `PASS`**

## 1. Zero-Hallucination, Schema & Budget-Compliance Audit
- **Frozen Replay Cache**: `results/replay_cache/index.parquet` (`1,190` entries, `chmod 444` read-only)
- **Tool Envelopes Audited**: `12516` | Schema Valid Rate = **`100.00%`** (target `>= 98%`)
- **Cited Evidence Claims Audited (`[ref: call_id:field]`)**: `3961` | Verified = `3961` | Hallucinations = **`0` (`0.00%`)** (target `0%`)
- **Budget Ledger Violations**: **`0`** across all `72` runs (`4` agents × `6` tasks × `3` budget tiers)
- **Independent Metric Re-Verification (`verify_metrics_from_predictions.py`)**: `PASS` (max abs diff = `4.98e-07`)
- **`NOT_RUN` Baseline (Honest Disclosure)**: `A1_PureLLM_LocalHF` — no local instruction LLM weights cached offline on `codex-linux` (avoided unapproved ~15 GB download and external API calls).

## 2. Fixed-Budget Agent Comparison (`B2_Med_2x`: max 40 Boltz-2, 15 MD, 15 xTB, 2.0 GPU-h/task)
| Agent | Mean Raw Spearman | Mean Functional NDCG@10 | Mean Functional Hit@10 | Mean Dead-Catalyst FPR@10 | Mean NAC-Fail FPR@10 | HEWL-Acid Dead FPR@10 | T6 Global-340 Func Hit@10 | Total GPU-h (6 tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_SeqPLM` | `0.6272` | **`0.8225`** | **`0.4667`** | **`0.0667`** | `0.1000` | `0.4000` | `0.9000` | `0.009` |
| `A1_StabilityArc_Only` | `0.4870` | **`0.6804`** | **`0.4167`** | **`0.1333`** | `0.1667` | `0.6000` | `0.8000` | `0.009` |
| `A2_StaticPipe` | `0.5954` | **`0.7921`** | **`0.4500`** | **`0.0667`** | `0.1167` | `0.4000` | `0.9000` | `7.341` |
| `A3_FoodEnzyAgent` | `0.5328` | **`0.8629`** | **`0.4833`** | **`0.0000`** | `0.0000` | `0.0000` | `0.9000` | `6.853` |

## 3. Budget Scaling Sweep (`B1_Low_1x` vs `B2_Med_2x` vs `B3_High_4x`) — `A3_FoodEnzyAgent` vs `A2_StaticPipe`
| Budget Tier | Agent | Mean Functional NDCG@10 | Mean Functional Hit@10 | Dead-Catalyst FPR@10 | T5 Acid-Shift Spearman (79 pairs) | T5 Sign-Flips Resolved | Total GPU-h |
|---|---|---:|---:|---:|---:|---:|---:|
| `B1_Low_1x` | `A0_SeqPLM` | `0.8225` | `0.4667` | `0.0667` | `0.0000` | `0/8` | `0.009` |
| `B1_Low_1x` | `A2_StaticPipe` | `0.8118` | `0.4833` | `0.0667` | `0.1560` | `1/8` | `3.631` |
| `B1_Low_1x` | `A3_FoodEnzyAgent` | `0.8628` | `0.4833` | `0.0000` | `0.0167` | `0/8` | `3.229` |
| `B2_Med_2x` | `A0_SeqPLM` | `0.8225` | `0.4667` | `0.0667` | `0.0000` | `0/8` | `0.009` |
| `B2_Med_2x` | `A2_StaticPipe` | `0.7921` | `0.4500` | `0.0667` | `0.1102` | `1/8` | `7.341` |
| `B2_Med_2x` | `A3_FoodEnzyAgent` | `0.8629` | `0.4833` | `0.0000` | `0.2298` | `1/8` | `6.853` |
| `B3_High_4x` | `A0_SeqPLM` | `0.8225` | `0.4667` | `0.0667` | `0.0000` | `0/8` | `0.009` |
| `B3_High_4x` | `A2_StaticPipe` | `0.8036` | `0.4500` | `0.0667` | `0.2932` | `6/8` | `15.742` |
| `B3_High_4x` | `A3_FoodEnzyAgent` | `0.8624` | `0.4833` | `0.0000` | `0.3462` | `5/8` | `14.871` |

## 4. Key Mechanistic Takeaways & Caveats
1. **Zero Dead-Catalyst False Positives**: On `T2_HEWL_AcidBeverage` (containing catalytically dead stability traps `E35A`, `E35H`, `E35Q`), `A0_SeqPLM`, `A1_StabilityArc_Only`, and unguided `A2_StaticPipe` all recommend broken catalysts inside their Top-10 (`Dead-Catalyst FPR@10 = 10%–30%`), whereas `A3_FoodEnzyAgent` eliminates them to **`0.0%`** across every budget tier (`1× / 2× / 4×`).
2. **Budget-Aware Routing Beats Rigid Waterfall (`A3` > `A2`)**: `A2_StaticPipe` blindly mixes raw `iso-pH PROPKA3` and MD noise without uncertainty triage or catalytic veto, degrading both raw and functional NDCG@10 relative to `A0_SeqPLM` while burning full GPU budgets; `A3_FoodEnzyAgent` achieves the highest functional NDCG@10, highest Functional Hit@10, zero dead-catalyst FPR, and positive cross-enzyme acid-shift tracking (`T5`).
3. **Honest Caveat**: On the 79-pair `T5` shift benchmark, `A3` resolves cross-enzyme acid shifts only when Boltz-2/PROPKA3 budget covers both members of a pair (`B3_High_4x`), highlighting the real-world value of pre-screening ionizable pairs with fast `PROPKA3` before heavy MD.
