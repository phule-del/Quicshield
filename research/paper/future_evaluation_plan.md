# Future Evaluation Framework and Experimental Protocol for QuicShield AI

**Document Class**: Experimental Protocol and Evaluation Methodology (Theory-Only)  
**Target Project**: QuicShield AI  
**Author**: Antigravity Cybersecurity and Machine Learning Research Division  
**Date**: October 2026  

---

## 1. Evaluation Philosophy and Methodological Principles

A primary critique of machine learning in network intrusion detection is the widespread reporting of near-perfect benchmark metrics ($>99\%$ accuracy) that collapse upon deployment in operational environments (Sommer & Paxson, 2010; Arp et al., 2022). This failure stems from reliance on synthetic datasets with trivial linear separability, chronological data leakage, and improper evaluation metrics that conceal high false alarm volumes.

This document establishes the **future evaluation protocol** for QuicShield AI. In strict adherence to academic integrity guidelines, **no experimental numbers, benchmark scores, or simulated metrics are manufactured**. This protocol specifies the mathematical metrics, dataset splits, ablation procedures, and operational benchmarking required to establish empirical validity in future research phases.

---

## 2. Formal Mathematical Definition of Evaluation Metrics

Because network traffic is characterized by extreme class imbalance—where malicious flows constitute less than 0.1% of total enterprise volume—evaluating systems primarily on overall accuracy is fundamentally misleading. The evaluation framework deploys five distinct classes of metrics:

### 2.1 Confusion Matrix Primitives
For class $k \in \{\text{benign}, \text{malicious}, \text{suspicious}\}$:
- **True Positives ($TP_k$)**: Correctly identified instances of class $k$.
- **False Positives ($FP_k$)**: Instances of other classes incorrectly classified as class $k$.
- **True Negatives ($TN_k$)**: Instances not belonging to class $k$ correctly identified as non-$k$.
- **False Negatives ($FN_k$)**: Instances of class $k$ incorrectly identified as other classes.

### 2.2 Class-Level and Macro-Averaged Performance
1. **Precision ($P_k$)**:
   $$P_k = \frac{TP_k}{TP_k + FP_k}$$
2. **Recall / Detection Rate ($R_k$)**:
   $$R_k = \frac{TP_k}{TP_k + FN_k}$$
3. **Macro-Averaged F1-Score ($\text{F1}_{\text{macro}}$)**:
   Computes the unweighted mean of class-specific F1-scores, ensuring minority attack classes contribute equally regardless of sample frequency:
   $$\text{F1}_k = \frac{2 \cdot P_k \cdot R_k}{P_k + R_k}, \quad \text{F1}_{\text{macro}} = \frac{1}{K} \sum_{k=1}^K \text{F1}_k$$
4. **Matthews Correlation Coefficient (MCC)**:
   A balanced metric that produces a high score only if the prediction obtained good results across all four confusion matrix categories:
   $$\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}$$

### 2.3 Threshold-Independent Curve Metrics
1. **Receiver Operating Characteristic (ROC) & ROC-AUC**:
   Plots True Positive Rate ($TPR = R$) against False Positive Rate ($FPR = \frac{FP}{FP + TN}$).
2. **Precision-Recall (PR) Curves & Average Precision (PR-AUC)**:
   As established by Davis & Goadrich (2006) [36], in heavily imbalanced network intrusion datasets, PR curves provide an informative assessment because they are not inflated by large true negative counts ($TN$).
   $$\text{PR-AUC} = \sum_n (R_n - R_{n-1}) P_n$$
3. **Operational False Positive Rate at High Recall ($FPR@R=0.90$)**:
   Evaluates the specific false alarm rate incurred when the detection threshold is tuned to guarantee a 90% attack detection rate:
   $$FPR@R=0.90 = \frac{FP}{FP + TN} \quad \text{subject to } R \ge 0.90$$

### 2.4 Probability Calibration Metrics
To ensure the Tier-1 XGBoost probabilities and Beta-Binomial confidence scores represent authentic event likelihoods, calibration is evaluated via the **Brier Score (BS)** and **Expected Calibration Error (ECE)**:
$$\text{BS} = \frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K \left( \hat{p}_{ik} - y_{ik} \right)^2$$
Dividing predictions into $M$ confidence bins $\{B_m\}_{m=1}^M$:
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

### 2.5 Operational SOC Metrics
1. **False Alarms per Unit Time ($\text{FAR}_{\text{time}}$)**:
   $$\text{FAR}_{\text{hour}} = \frac{\sum \text{False Alarms}}{\text{Total Monitoring Hours}}$$
2. **Feature Extraction and Inference Latency ($\tau_{\text{flow}}$)**:
   The end-to-end wall-clock time required to parse Zeek records, compute 54 features, evaluate Tier 1 and Tier 2 models, compute Bayesian fusion, and emit a JSON alert (measured in milliseconds per flow).
3. **Peak Flow Throughput**: Maximum sustainable flow evaluations per second ($\text{flows/s}$) on standard multi-core hardware without queue backpressure.

---

## 3. Multi-Dataset Experimental Strategy

Future empirical validation will benchmark QuicShield across three complementary, non-synthetic datasets:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      MULTI-DATASET BENCHMARK SUITE                          │
├───────────────────────┬─────────────────────────────┬───────────────────────┤
│ Dataset Name          │ Environment & Nature        │ Primary Role          │
├───────────────────────┼─────────────────────────────┼───────────────────────┤
│ CESNET-QUIC22         │ 100 Gbps ISP backbone lines │ Real-world background,│
│ (Luxemburk & Cejka)   │ 153M flows, 102 web classes │ temporal data drift   │
├───────────────────────┼─────────────────────────────┼───────────────────────┤
│ VisQUIC               │ Multi-implementation lab    │ Handshake diversity,  │
│ (Gahtan et al.)       │ 100k traces, SSL keys       │ ground-truth payload  │
├───────────────────────┼─────────────────────────────┼───────────────────────┤
│ QuicShield Live Lab   │ Isolated enterprise testbed │ Real C2 (Merlin),     │
│ (Active Penetration)  │ Real network switches & APs │ live 0-RTT & migration│
└───────────────────────┴─────────────────────────────┴───────────────────────┘
```

### 3.1 Benchmark 1: CESNET-QUIC22 (Natural Backbone Traffic)
- **Source**: CESNET backbone network (Luxemburk & Cejka, 2023).
- **Scale**: 153 million flows collected over 4 consecutive weeks.
- **Protocol**: Standardized chronological train/val/test splits using Week 1 and 2 for training, Week 3 for validation, and Week 4 for test. This strictly eliminates temporal data leakage and measures robustness against natural concept drift.
- **Role**: Validates false positive suppression and Tier-2 BGMM baseline stability on high-throughput benign traffic.

### 3.2 Benchmark 2: VisQUIC (Handshake Diversity)
- **Source**: Technion multi-client capture (Gahtan et al., 2023).
- **Scale**: Over 100,000 traces spanning 44,000 URLs across three major implementations (Chromium QUIC, Facebook mvfst, Cloudflare quiche).
- **Role**: Validates the generalizability of Tier-1 fingerprint and behavioral features across diverse client software stacks without implementation over-fitting.

### 3.3 Benchmark 3: QuicShield Active Attack Testbed
- **Source**: Controlled, isolated cyber range.
- **Attack Injections**:
  1. **Real QUIC C2**: Deploying the Merlin C2 framework over HTTP/3 with variable sleep jitter.
  2. **Physical Connection Migration**: Generating genuine Wi-Fi to cellular LTE handoffs on physical mobile devices, contrasted against simulated rapid CID cycling.
  3. **0-RTT Replay Floods**: Capturing valid 0-RTT Initial packets and replaying them across network paths to trigger server replay rejection and `RSTO` resets.
- **Role**: Establishes true positive detection rates and validates the dedicated migration and 0-RTT feature extractors under non-synthetic physical conditions.

---

## 4. Formal Ablation Protocol

To isolate the marginal contribution of each architectural tier and feature family, future experiments will execute a standardized 5-variant ablation study:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         ABLATION STUDY STRUCTURE                            │
├─────────┬──────────────────────┬────────────────────────┬───────────────────┤
│ Variant │ Feature Subspace     │ Monitored Dimensions   │ Architectural Tier│
├─────────┼──────────────────────┼────────────────────────┼───────────────────┤
│ Model A │ Fingerprint Only     │ Handshake & Transport  │ Tier 1 (XGBoost)  │
├─────────┼──────────────────────┼────────────────────────┼───────────────────┤
│ Model B │ Behavior Only        │ Timing, IAT, Bursts    │ Tier 1 (XGBoost)  │
├─────────┼──────────────────────┼────────────────────────┼───────────────────┤
│ Model C │ Fingerprint + Behav. │ Composite Flow Vector  │ Tier 1 (XGBoost)  │
├─────────┼──────────────────────┼────────────────────────┼───────────────────┤
│ Model D │ Full (FP + Beh + Ctx)│ All 54 Numeric Features│ Tier 1 (XGBoost)  │
├─────────┼──────────────────────┼────────────────────────┼───────────────────┤
│ D_fused │ Full + Baseline      │ Tier 1 + Tier 2 BGMM   │ Beta-Binomial Fuse│
└─────────┴──────────────────────┴────────────────────────┴───────────────────┘
```

### 4.1 Resolving the Fusion Layer Evaluation
In future runs, the two bugs identified in the project audit will be formally corrected:
1. **Label Permutation Alignment**: Ensuring `LABEL_CLASSES` in `run_ablation.py` matches the alphabetical order generated by scikit-learn's `LabelEncoder` (`0: benign`, `1: malicious`, `2: suspicious`).
2. **Threshold Calibration**: Adjusting the decision thresholds to align with the uninformative prior confidence floors:
   $$\tau_{\text{sus}} = 0.37, \quad \tau_{\text{mal}} = 0.48$$

---

## 5. Standardized Reporting Placeholders for Future Work

The following tables define the formal schemas for reporting future empirical findings. In accordance with strict academic guidelines, **all entries are left as unpopulated placeholders (`[TBD]`)**:

### Table I: Comprehensive Classification Performance on Real-World Benchmarks
*(To be populated following execution of the multi-dataset benchmark suite)*

| Dataset | Model Variant | $\text{F1}_{\text{macro}}$ | $\text{F1}_{\text{benign}}$ | $\text{F1}_{\text{suspicious}}$ | $\text{F1}_{\text{malicious}}$ | PR-AUC | ROC-AUC | MCC | $FPR@R=0.90$ |
|---|---|---|---|---|---|---|---|---|---|
| **CESNET-QUIC22** | Model A (FP) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| | Model B (BEH) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| | Model C (FP+BEH) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| | Model D (Full T1) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| | Model D_fused | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **VisQUIC** | Model D (Full T1) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| | Model D_fused | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Active Testbed** | Model D (Full T1) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| | Model D_fused | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

### Table II: Computational Complexity and Operational Resource Overhead
*(To be populated on standard dedicated monitoring server: AMD EPYC 7742 / 64 GB RAM / Zeek 6.0)*

| Pipeline Stage | Mean Latency ($\mu$) | 95th Percentile ($p_{95}$) | Peak Memory (RSS) | Max Sustainable Throughput |
|---|---|---|---|---|
| Zeek Log Ingestion & Parsing | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` | `[TBD] flows/s` |
| Feature Extraction (61 Features) | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` | `[TBD] flows/s` |
| Tier 1 XGBoost Inference | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` | `[TBD] flows/s` |
| Tier 2 BGMM Anomaly Scoring | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` | `[TBD] flows/s` |
| Beta-Binomial Confidence Fusion | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` | `[TBD] flows/s` |
| TreeSHAP Local Attribution (Top 5)| `[TBD] ms` | `[TBD] ms` | `[TBD] MB` | `[TBD] flows/s` |
| Splunk HEC JSON Serialization & POST| `[TBD] ms` | `[TBD] ms` | `[TBD] MB` | `[TBD] events/s` |
| **Total End-to-End Pipeline** | `[TBD] ms` | `[TBD] ms` | `[TBD] MB` | `[TBD] flows/s` |

---

## 6. Threat to Validity Mitigation Plan

In executing this evaluation plan, future work must explicitly address three threats to validity:
1. **Adversarial Traffic Padding**: Adversaries can leverage QUIC `PADDING` frames to alter packet size distributions artificially. Future evaluations will assess model robustness against varying levels of random packet padding.
2. **Multiplexing Confounders**: In HTTP/3, multiple concurrent resource requests share a single QUIC connection. Future work must test whether web multiplexing degrades flow-timing feature quality relative to isolated flows.
3. **Analyst Fatigue Simulation**: Evaluating whether the Beta-Binomial analyst feedback loop converges stably without oscillations when human analysts make occasional classification errors.
