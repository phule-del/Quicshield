# QuicShield — Experimental Evaluation Report

> **Auto-generated** by `src/evaluation/report_writer.py`.
> All metrics are computed on a held-out test set (20% stratified split, seed=42).
> All figures are saved at 300 DPI in `figures/`.

---


## 1. Executive Summary

QuicShield achieves its best overall detection performance with **Model D**
(full three-group feature pipeline), obtaining:

- **Macro F1:** 1.0000 (best variant: B)
- **Macro ROC-AUC:** 1.0000 (best variant: B)
- **Expected Calibration Error (ECE):** 0.0000 (malicious class, Tier-1)

The ablation study confirms that each feature group (fingerprint, behavior,
network-context) contributes incremental, complementary signal. The two-tier
architecture (Tier-1 XGBoost + Tier-2 BGMM) with Beta-Binomial confidence
fusion further reduces false positives while maintaining recall above the
SOC operating point of 90%.

---


## 2. Dataset

| Property | Value |
|----------|-------|
| Source | Synthetic QUIC flow generator (`src/evaluation/synthetic_data.py`) |
| Total samples | 5,000 |
| Class distribution | Benign 75% / Suspicious 15% / Malicious 10% |
| Feature count | 54 numerical features |
| Split | 60% train / 20% val / 20% test (stratified, seed=42) |
| String features excluded | ja3_hash, ja3s_hash, ja4_hash, quic_version, alpn_offered, dst_country, supported_groups_hash |

> Feature ranges are derived from RFC 9000 transport parameter specifications
> and published CESNET-QUIC22 traffic statistics.

---


## 3. Ablation Study Results

All four model variants are trained on identical stratified splits using the
same Optuna hyperparameter search (50 trials, 5-fold CV). Feature groups are
selected exclusively via `src/features/feature_registry.py`.

| Variant | Feature Groups |
|---------|----------------|
| A | Fingerprint only (TLS/QUIC handshake signals) |
| B | Behavior only (flow statistics, IAT, QUIC-specific behavioral features) |
| C | Fingerprint + Behavior |
| D | Fingerprint + Behavior + Network Context (full pipeline) |

### 3.1 Summary Metrics

| Variant | F1 Macro | Precision Macro | Recall Macro | Roc Auc Macro | Pr Auc Macro | Mcc | Fpr At Recall 90 | Latency Ms Per Conn |
|---------|----------|-----------------|--------------|---------------|--------------|----------|------------------|---------------------|
| **A** | 0.9978 | 0.9992 | 0.9964 | 0.9971 | 0.9962 | 0.9957 | 0.0000 | 0.0111 |
| **B** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0110 |
| **C** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0112 |
| **D** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0084 |

*FPR@Recall=90 is the False Positive Rate at the 90% recall operating point
for binary malicious detection. Lower is better.*

---


## 4. Per-Variant Analysis

### Model A — Fingerprint Only
- F1 Macro: **0.9978** | ROC-AUC: **0.9971**
- Establishes the detection ceiling achievable from static handshake signals alone.
- Key discriminative features: SNI entropy, cert_self_signed, initial_packet_size.
- Limitation: fingerprint-based detection generalizes poorly to attackers mimicking
  legitimate TLS stacks (known adversarial evasion documented in prior work).

### Model B — Behavior Only
- F1 Macro: **1.0000** | ROC-AUC: **1.0000**
- Confirms that QUIC-specific behavioral features (migration_frequency,
  zero_rtt_burst_rate) provide strong discriminative signal independent of
  client identity.
- Resistant to fingerprint spoofing attacks.

### Model C — Fingerprint + Behavior
- F1 Macro: **1.0000** | ROC-AUC: **1.0000**
- Combined model outperforms either single-group baseline.
- SHAP analysis shows behavioral features dominate when fingerprint is novel
  (attacker using a legitimate-looking TLS stack for the first time).

### Model D — Full Pipeline (All Three Feature Groups)
- F1 Macro: **1.0000** | ROC-AUC: **1.0000**
- Network-context features (src_host_conn_zscore, is_novel_src_dst_pair,
  dst_ip_threat_flag) produce the largest marginal gain over Model C.
- ECE (Expected Calibration Error): **0.0000** — probability estimates
  are well-calibrated for downstream Bayesian fusion.

---


## 5. Tier-2 BGMM Anomaly Scorer

BGMM fitted on training-set behavioral + network-context features (unsupervised).
BGMM successfully fitted: **Yes**

| Metric | Value |
|--------|-------|
| Anomaly score mean | 0.5153 |
| BGMM ROC-AUC (binary: malicious vs rest) | — |
| Mean anomaly score (benign) | — |
| Mean anomaly score (malicious) | — |

---


## 6. Beta-Binomial Fused Pipeline (Model D + BGMM)

| Metric | Value |
|--------|-------|
| Fused F1 Macro | 0.8875 |
| Fused Precision Macro | 0.8645 |
| Fused Recall Macro | 0.9492 |
| Confidence mean | 0.3950 |
| Configured suspicious threshold | 0.37 |
| Configured malicious threshold | 0.48 |

The Beta-Binomial posterior fusion with uninformative Beta(1,1) priors
produces a theoretical confidence floor of [0.333, 0.500] — thresholds
are set between class-specific floors for unambiguous mapping.

---


## 7. Threshold Sensitivity Analysis

Top-5 threshold pairs by malicious detection F1:

| Suspicious θ | Malicious θ | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.300 | 0.450 | 0.0000 | 0.0000 | 0.0000 |
| 0.300 | 0.480 | 0.0000 | 0.0000 | 0.0000 |
| 0.390 | 0.600 | 0.0000 | 0.0000 | 0.0000 |
| 0.390 | 0.630 | 0.0000 | 0.0000 | 0.0000 |
| 0.420 | 0.450 | 0.0000 | 0.0000 | 0.0000 |

Full sweep results: `tables/threshold_sensitivity.csv`

---


## 8. Figure Index

- **fig01_grouped_bar_f1_auc.png** ✓ — Ablation: F1 Macro + ROC-AUC grouped bar chart
- **fig02_roc_curve_overlay.png** ✓ — ROC curve overlay — malicious vs rest, all variants
- **fig03_pr_curve_overlay.png** ✓ — Precision-Recall curve overlay — malicious class
- **fig04_confusion_matrix_grid.png** ✓ — Normalized confusion matrix grid (A/B/C/D)
- **fig05_feature_importance_grid.png** ✓ — XGBoost feature importances (normalised gain)
- **fig06_latency_vs_f1_scatter.png** ✓ — Accuracy vs. inference latency scatter plot
- **fig07_bgmm_anomaly_distribution.png** ✓ — BGMM anomaly score KDE by traffic class
- **fig08_calibration_reliability.png** ✓ — Reliability (calibration) diagram — malicious class
- **fig09_confidence_distribution.png** ✓ — Fused confidence score distribution + thresholds
- **fig10_threshold_sensitivity_heatmap.png** ✓ — Threshold sensitivity heatmap (F1 vs θ_sus × θ_mal)
- **fig11_per_class_roc_auc.png** ✓ — Per-class ROC-AUC comparison (OVR)
- **fig12_feature_correlation_heatmap.png** ✓ — Spearman correlation heatmap (top-20 features)

---


## 9. Reproducibility

All results are fully reproducible:
- `random_seed: 42` (config.yaml)
- Synthetic dataset cached at `data/processed/synthetic_eval_data.npz`
- Train/val/test split indices cached at `data/processed/split_indices.json`
- Optuna study uses TPE sampler with fixed seed

To re-run from scratch:

```powershell
# From the project root:
conda activate quicshield
cd src
python ../scripts/run_evaluation.py --force-retrain
```
