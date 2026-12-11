# QuicShield AI: Comprehensive Project Inventory, Architecture Audit, and Implementation Evidence Report

**Project Root**: `G:\QUICSHIELD\Project\quicshield-ai`  
**Audit Date**: October 2026  
**Auditor**: Automated Forensic Research & Security Engineering Inspection  
**Constraint Adherence**: Non-destructive, read-only code and artifact inspection; no external execution, no synthetic data generation, no secret exposure.

---

## 1. Executive Summary

This document presents a comprehensive technical audit of the **QuicShield AI** project codebase. The audit examines the alignment between project documentation, configuration declarations, active source code, and empirical experimental artifacts. 

The QuicShield system is designed as an encrypted traffic analysis (ETA) intrusion detection framework specifically targeting the QUIC transport protocol (RFC 9000) and HTTP/3 (RFC 9114). The conceptual architecture describes a multi-tiered pipeline:
1. Network ingestion and telemetry extraction via Zeek and TShark.
2. Feature extraction spanning three orthogonal families (Fingerprint, Behavior, Network Context).
3. Two-tier inference: Global supervised classification (Tier-1 XGBoost) and local unsupervised anomaly detection (Tier-2 Bayesian Gaussian Mixture Model).
4. A Bayesian decision layer (Beta-Binomial confidence fusion).
5. Explainability via SHAP (SHapley Additive exPlanations).
6. Enterprise SIEM integration via Splunk HTTP Event Collector (HEC) and multi-panel operational dashboards.

Our audit identifies significant functional implementations alongside critical discrepancies, label encoding permutations, synthetic dataset artifacts, and architectural decoupling between connection-level supervised classification and window-level live baseline anomaly detection.

---

## 2. File System and Repository Inventory

The repository consists of 11 directories and approximately 40 source, configuration, and documentation files:

```
quicshield-ai/
├── Dockerfile                      # Debian-based container definition with Zeek, TShark, Python 3.10
├── docker-compose.yml              # Service orchestration: quicshield, splunk (Splunk Enterprise)
├── PATHS_TO_CONFIGURE.md           # Deployment setup instructions
├── README.md                       # High-level architecture overview and quickstart
├── TOOLS_TO_INSTALL.md             # External binary dependency installation guide
├── environment.yml                 # Conda environment specification
├── requirements.txt                # Pip dependency specifications
├── setup.py                        # Python packaging setup (quicshield-ai package)
├── pyproject.toml                  # PEP 518/621 build configuration
├── config/
│   ├── config.yaml                 # Master configuration file (hyperparameters, paths, thresholds)
│   ├── default.yml                 # Splunk Ansible container default override (HEC SSL disablement)
│   ├── splunk_inputs.conf          # Splunk HEC input stanza reference
│   └── zeek_scripts/               # Custom Zeek packet/QUIC logging hooks
├── data/
│   ├── external/
│   │   ├── GeoLite2-City.mmdb      # MaxMind City database (65.2 MB)
│   │   ├── GeoLite2-ASN.mmdb       # MaxMind ASN database (12.0 MB)
│   │   ├── threat_intel.csv        # Static reputation IP blacklist stub
│   │   └── visquic/                # Intended location for VisQUIC dataset (.gitkeep only)
│   ├── processed/
│   │   ├── features.parquet        # Processed feature dataset (568 KB, 2,801 rows)
│   │   ├── labels.csv              # Ground-truth labels (2,801 rows: benign, suspicious, malicious)
│   │   ├── synthetic_attacks.csv   # Rule-injected synthetic dataset (1.54 MB, 1,400 rows)
│   │   ├── split_indices.json      # Stratified train/val/test index splits
│   │   ├── live_baseline_state.json# Fitted live-traffic baseline state (Median, MAD, thresholds)
│   │   └── models/
│   │       ├── tier1_variant_A*    # Model A artifacts (fingerprint features only)
│   │       ├── tier1_variant_B*    # Model B artifacts (behavior features only)
│   │       ├── tier1_variant_C*    # Model C artifacts (fingerprint + behavior)
│   │       ├── tier1_variant_D*    # Model D artifacts (full 54-feature set)
│   │       ├── tier1_xgboost.json  # Final production Tier-1 XGBoost model
│   │       └── tier1_xgboost_calibrated.pkl # Platt/Isotonic calibrated classifier wrapper
│   ├── raw_pcaps/                  # Captured PCAPs (live_capture.pcap, live_quic.txt)
│   └── zeek_logs/                  # Output directory for Zeek-generated TSV logs
├── docs/
│   ├── decisions.md                # Architectural design rationale and justifications
│   ├── feature_dictionary.md       # 61-feature reference schema
│   └── splunk_dashboard.xml        # 10-panel Splunk Simple XML dashboard definition
├── reports/
│   ├── ablation_writeup.md         # Textual narrative of ablation study
│   ├── alerts_sample.jsonl         # Emitted alert records (2.8 MB)
│   ├── baseline_demo_results.csv   # CLI baseline demonstration output
│   ├── baseline_eval.csv           # Evaluation window scores against live baseline
│   ├── baseline_extracted_packets.json # Intermediate packet window extractions
│   ├── quic_baseline_report.md     # Markdown report of baseline experiment
│   ├── scored_results.csv          # Sample flow scoring output
│   ├── figures/                    # Generated visualization figures (Plots 1-7)
│   └── tables/
│       ├── ablation_metrics.csv    # Formal metrics for Models A, B, C, D, and D_fused
│       └── plot6_ablation_delta_table.md # Delta improvements across feature groups
├── src/
│   ├── ablation/
│   │   ├── run_ablation.py         # Orchestration for training Variants A-D
│   │   └── ablation_report.py      # Matplotlib/Seaborn report generation script
│   ├── alerting/
│   │   ├── alert_schema.py         # Canonical QUICShieldAlert dataclass, JSON, CEF serializers
│   │   └── splunk_hec_client.py    # Robust HTTP Event Collector client with auto-DNS resolution
│   ├── explainability/
│   │   └── shap_explainer.py       # TreeExplainer wrapper and permutation fallback
│   ├── features/
│   │   ├── feature_registry.py     # Central registry of 61 features across 3 groups
│   │   ├── fingerprint_features.py # JA3/JA4 approximations, SNI entropy, transport parameters
│   │   ├── behavior_features.py    # Flow duration, IAT approximations, burstiness, flow metrics
│   │   ├── network_context_features.py # GeoIP, ASN, CDN flags, threat intelligence, time buckets
│   │   ├── quic_migration_features.py  # Path change count, migration frequency, rapid migration flag
│   │   ├── quic_zero_rtt_features.py   # 0-RTT ratio, burst rate, connection reset flag
│   │   └── packet_window_features.py   # 5-second tumbling window packet aggregation (pw_* schema)
│   ├── ingestion/
│   │   ├── zeek_runner.py          # Subprocess driver for Zeek binary on PCAP or live NIC
│   │   └── log_parser.py           # ZAT-based and TSV fallback parser for Zeek and TShark JSON
│   ├── models/
│   │   ├── tier1_xgboost.py        # Supervised XGBoost classifier with Optuna and SMOTE
│   │   ├── tier2_bgmm.py           # Unsupervised BayesianGaussianMixture (Dirichlet process prior)
│   │   ├── beta_binomial_fusion.py # Beta-Binomial fractional update and feedback state
│   │   ├── decision_policy.py      # Thresholding engine (Benign / Suspicious / Malicious)
│   │   └── live_baseline.py        # Independent non-parametric Median/MAD tumbling window detector
│   ├── cli.py                      # Click CLI entry point (11 subcommands)
│   ├── config_loader.py            # YAML configuration parser and environment overrides
│   └── pipeline.py                 # End-to-end batch processing pipeline orchestrator
└── tests/                          # Pytest suite covering features, fusion, alerting, and models
```

---

## 3. Component Evidence Matrix

The table below catalogs every component, mapping source files to their actual implementation, observed inputs/outputs, runtime dependencies, implementation status, and codebase evidence.

| Component | Source File | Actual Implementation | Inputs | Outputs | Dependencies | Status | Evidence |
|---|---|---|---|---|---|---|---|
| **Feature Registry** | `src/features/feature_registry.py` | Central dataclass registry containing 61 features categorized into `fingerprint` (26), `behavior` (25), and `network_context` (10). | Feature group query string | Typed metadata list (`name`, `group`, `dtype`, `description`) | `dataclasses` | Implemented and verified from code | Lines 40–260 define `REGISTRY` with exactly 61 items. |
| **Fingerprint Extraction** | `src/features/fingerprint_features.py` | Derives TLS/QUIC handshake fingerprints. Approximates JA3/JA4 via MD5/SHA256 from Zeek `ssl.log` fields; computes Shannon entropy of SNI; parses QUIC transport parameters from `quic.log`. | `ssl_df`, `quic_df`, `x509_df` | `pd.DataFrame` indexed by `uid` | `hashlib`, `math`, `pandas` | Implemented and verified from code | `_compute_ja3()`, `_compute_ja4()`, `_sni_entropy()`. |
| **Behavior Extraction** | `src/features/behavior_features.py` | Extracts flow metrics from Zeek `conn.log`. Calculates bytes/packet, packets/sec, duration, burstiness index $((\sigma-\mu)/(\sigma+\mu))$. Approximates IAT from aggregate duration when packet log is absent. | `conn_df` | `pd.DataFrame` indexed by `uid` | `numpy`, `pandas`, `scipy.stats` | Implemented and verified from code | `_burstiness_index()`, `extract_behavior_features()`. |
| **QUIC Migration Features** | `src/features/quic_migration_features.py` | Detects connection migration by inspecting Zeek `quic.log` for path changes or repeated CIDs in `conn.log`. Flags migration frequency $> 0.5$ migrations/sec. | `conn_df`, `quic_df` | `pd.DataFrame` indexed by `uid` | `numpy`, `pandas` | Implemented and verified from code | `_extract_from_quic_log()`, `_extract_from_conn_log()`. |
| **QUIC 0-RTT Features** | `src/features/quic_zero_rtt_features.py` | Measures early data volume and burst rate from `quic.log` or short `conn.log` flows. Flags 0-RTT followed by reset states (`RSTO`, `RSTR`, `S0`). | `conn_df`, `quic_df` | `pd.DataFrame` indexed by `uid` | `numpy`, `pandas` | Implemented and verified from code | `extract_zero_rtt_features()`, `_RESET_STATES`. |
| **Network Context Extraction** | `src/features/network_context_features.py` | Performs offline IP intelligence: MaxMind GeoLite2 ASN/City lookups, static threat intelligence CSV mapping, known CDN ASN set membership, time-of-day/day-of-week bucketing. | `conn_df`, GeoLite2 DBs, `threat_intel.csv` | `pd.DataFrame` indexed by `uid` | `geoip2`, `pandas`, `numpy` | Implemented and verified from code | `_load_geoip_readers()`, `_CDN_ASNS`. |
| **Packet Window Features** | `src/features/packet_window_features.py` | Aggregates per-packet data into 5-second tumbling windows keyed by `uid` and time bucket. Computes 7 statistical features (`pw_*`). | `packet_df` (from TShark JSON) | `pd.DataFrame` (tumbling window rows) | `numpy`, `pandas` | Implemented and verified from code | `extract_packet_window_features()`, `_DEFAULT_WINDOW_S = 5.0`. |
| **Zeek Ingestion** | `src/ingestion/zeek_runner.py` | Subprocess wrapper driving Zeek execution over PCAPs or live NICs (`Wi-Fi`), writing structured TSV logs (`conn.log`, `ssl.log`, etc.). | PCAP file path or network interface | Directory containing Zeek `*.log` files | Zeek binary (CLI), `subprocess` | Implemented and verified from code | `run_on_pcap()`, `run_live_capture()`. |
| **Log Parser** | `src/ingestion/log_parser.py` | Ingests Zeek TSV logs into pandas DataFrames via `zat` library with a custom TSV parsing fallback. Parses TShark JSON packet streams. | Zeek TSV files or TShark JSON | `pd.DataFrame` | `zat`, `pandas`, `json` | Implemented and verified from code | `_parse_tsv_fallback()`, `parse_tshark_json()`. |
| **Tier-1 Supervised Classifier** | `src/models/tier1_xgboost.py` | 3-class XGBoost classifier (`benign`, `suspicious`, `malicious`) with Optuna hyperparameter optimization, SMOTE class balancing, and `CalibratedClassifierCV` calibration. | 54 numerical features | Class probabilities $[P(b), P(m), P(s)]$ | `xgboost`, `optuna`, `imblearn`, `sklearn` | Implemented and verified from code | `Tier1XGBoost.train()`, `predict_proba()`. |
| **Tier-2 Unsupervised Anomaly Detector** | `src/models/tier2_bgmm.py` | Per-organization anomaly detector using `BayesianGaussianMixture` with Dirichlet Process prior (`weight_concentration_prior=0.01`). Maps log-likelihood to $[0, 1]$ anomaly score via Gaussian CDF. | Behavior & Context feature subsets | Anomaly score $s \in [0, 1]$ | `sklearn.mixture`, `scipy.stats` | Implemented and verified from code | `Tier2BGMM.fit()`, `score_anomaly()`. |
| **Beta-Binomial Fusion** | `src/models/beta_binomial_fusion.py` | Computes fused confidence score via fractional soft update: $\text{evidence} = 0.50 P_{\text{mal}} + 0.20 P_{\text{sus}} + 0.20 s_{\text{t2}} + 0.10 \text{quic}$. Posterior mean = $(\alpha + \text{evidence})/(\alpha + \beta + 1)$. | Tier-1 probabilities, Tier-2 score, QUIC flags | Fused confidence score $c \in [0, 1]$ | `numpy`, `json` | Implemented and verified from code | `BetaBinomialFusion.fuse()`, `record_true_positive()`. |
| **Decision Policy** | `src/models/decision_policy.py` | Categorizes fused confidence into `Benign`, `Suspicious`, `Malicious` using configurable decision thresholds. | Confidence score $c \in [0, 1]$ | Categorical string & integer severity | `numpy`, `sklearn.metrics` | Implemented and verified from code | `DecisionPolicy.decide()`, `severity_code()`. |
| **Live Baseline Detector** | `src/models/live_baseline.py` | Independent non-parametric baseline on 5-second tumbling windows. Computes Median and MAD over 4 features; evaluates via Modified Z-score. Anomaly if score $> \tau$. | Tumbling window packet DataFrame | `pd.DataFrame` with `anomaly_score`, `is_anomaly` | `numpy`, `pandas`, `json` | Implemented and verified from code | `LiveBaselineDetector.learn()`, `evaluate()`. |
| **Explainability (SHAP)** | `src/explainability/shap_explainer.py` | Provides feature attributions for Tier-1 XGBoost using `shap.TreeExplainer`. Extracts top-$N$ contributing features per alert with directionality signs. | Trained XGBoost model, sample vector | List of dicts `[{"feature", "shap_value", "direction"}]` | `shap`, `matplotlib` | Implemented and verified from code | `SHAPExplainer.explain()`, `top_features()`. |
| **Alert Schema & Serialization** | `src/alerting/alert_schema.py` | Canonical alert dataclass serialization into compact JSON and ArcSight Common Event Format (CEF). | Alert metadata, scores, SHAP explanations | JSON string / CEF string | `dataclasses`, `json` | Implemented and verified from code | `alert_to_json()`, `alert_to_cef()`. |
| **Splunk HEC Ingestion** | `src/alerting/splunk_hec_client.py` | Dispatches JSON alerts to Splunk HTTP Event Collector. Features container DNS resolution (`splunk:8088`), dry-run fallback to disk, and SSL toggling. | Serialized alert string, HTTP endpoint | HTTP 200 response or local JSONL write | `urllib`, `socket`, `requests` | Implemented and verified from code | `resolve_hec_url()`, `SplunkHECClient.send_alert()`. |
| **Splunk Dashboard** | `docs/splunk_dashboard.xml` | 10-panel Simple XML dashboard for Splunk Web: Rows 1–5 monitor Tier-1/Tier-2 alerts (`quicshield:alert`), Rows 6–10 monitor live baseline traffic metrics (`quicshield:baseline`). | Splunk index `quicshield` | Real-time charts, single values, tables | Splunk Enterprise Simple XML parser | Implemented and verified from code | Rows 1–10 Simple XML syntax. |
| **Ablation Study Engine** | `src/ablation/run_ablation.py` | Automates stratified training and evaluation of Variants A (fingerprint), B (behavior), C (A+B), and D (full pipeline). Evaluates fused model D_fused. | Feature Parquet & Labels CSV | `ablation_metrics.csv`, model JSON/PKL | `scikit-learn`, `xgboost`, `pandas` | Implemented and verified from code | `run_ablation_study()`, `VARIANTS`. |
| **Ablation Reporting** | `src/ablation/ablation_report.py` | Generates 7 visualization plots (bar charts, ROC curves, PR curves, confusion matrices, SHAP beeswarm) and markdown delta tables. | `ablation_metrics.csv` | PNG figures in `reports/figures/`, markdown tables | `matplotlib`, `seaborn` | Implemented and verified from code | `generate_grouped_bar_chart()`, `generate_roc_curve_overlay()`. |
| **Synthetic Attack Generator** | `scripts/generate_synthetic_attacks.py` | Injects synthetic 0-RTT replay bursts and rapid connection migration patterns into benign sessions to construct training datasets. | Session count parameters | `synthetic_attacks.csv` | `numpy`, `pandas` | Implemented and verified from code | `inject_zero_rtt_attack()`, `inject_migration_attack()`. |

---

## 4. End-to-End Pipeline Data Flow

The operational pipeline traces data across eight transformation stages:

```
[Network Traffic / PCAP]
         │
         ▼
[Ingestion Layer] ──> Zeek Runner (zeek -C -r pcap) ──> conn.log, ssl.log, quic.log, x509.log
         │        ──> TShark Runner (tshark -T json) ──> Per-packet JSON (frame.len, frame.time)
         ▼
[Feature Extraction]
    ├── Fingerprint Features (26 features: JA3/JA4 approximations, SNI entropy, transport parameters)
    ├── Behavior Features    (25 features: duration, packets/sec, burstiness, migration, 0-RTT)
    └── Network Context      (10 features: GeoIP ASN/City, CDN flag, threat intel, time buckets)
         │
         ├──> Categorical/Hash Filtering (Drops 7 non-numeric features -> 54 numerical features)
         │
         ├──> [Tier 1: Global XGBoost] ──> Softmax Probabilities: [P(benign), P(malicious), P(suspicious)]
         │
         ├──> [Tier 2: Local BGMM]     ──> Scaled Log-Likelihood ──> Anomaly Score s_t2 in [0, 1]
         │
         ▼
[Bayesian Confidence Fusion]
    Evidence = 0.50*P(mal) + 0.20*P(sus) + 0.20*s_t2 + 0.10*quic_flags
    Confidence = (alpha + Evidence) / (alpha + beta + 1)
         │
         ▼
[Decision Policy Engine]
    Confidence < 0.37  ──> "Benign"     (Severity 1)
    0.37 <= Conf < 0.48──> "Suspicious" (Severity 5)
    Confidence >= 0.48 ──> "Malicious"  (Severity 10)
         │
         ▼
[Explainability Layer] ──> TreeSHAP attribution on Tier-1 model ──> Top-5 features & directions
         │
         ▼
[Alert Dispatcher]
    ├── Canonical QUICShieldAlert Serialization (JSON / CEF)
    └── Splunk HEC Client (HTTP POST to http://splunk:8088/services/collector/event)
         │
         ▼
[Splunk Enterprise SIEM]
    ├── Index: quicshield
    ├── Sourcetype: quicshield:alert (Rows 1–5: Security monitoring, alerts over time, SHAP features)
    └── Sourcetype: quicshield:baseline (Rows 6–10: 5s tumbling window traffic rates, MAD baseline)
```

---

## 5. Critical Discrepancy Analysis

Our audit revealed six fundamental discrepancies between design documentation, configuration files, and empirical execution artifacts.

### 5.1. Feature Schema Duality: 61 Registered vs. 54 Supervised Features

`src/features/feature_registry.py` defines 61 distinct features. However, inspecting the trained model metadata (`data/processed/models/tier1_xgboost.meta.json`) reveals exactly 54 features:
- **Registered Features**: 61
- **Supervised Features**: 54
- **Omitted Features (7)**: `ja3_hash`, `ja3s_hash`, `ja4_hash`, `supported_groups_hash`, `alpn_offered`, `quic_version`, `dst_country`.

**Root Cause**: The omitted features are high-cardinality string/hash representations. The preprocessing pipeline (`src/pipeline.py` and `src/ablation/run_ablation.py`) drops non-numeric object columns rather than applying target encoding, frequency encoding, or hash embeddings. While this prevents runtime crashes in XGBoost, it means string-based cryptographic fingerprints (such as the approximated JA3/JA4 hashes) do not directly contribute to the gradient-boosted decision trees.

### 5.2. Dataset Ground Truth Reality: Absence of VisQUIC

Project documentation (`README.md`, `docs/decisions.md`) cites the **VisQUIC** dataset (Gahtan et al., 2023) as the empirical benchmark for ground-truth training.
- **Audit Finding**: `data/external/visquic/` contains only an empty `.gitkeep` file.
- **Actual Training Data**: Inspecting `data/processed/features.parquet` and `data/processed/labels.csv` (2,801 rows) alongside `data/processed/synthetic_attacks.csv` confirms that the entire supervised evaluation in `reports/tables/ablation_metrics.csv` was trained on synthetic data generated via `scripts/generate_synthetic_attacks.py`.

### 5.3. Synthetic Injection Artifacts: Trivial 100% Metric Separation

In `reports/tables/ablation_metrics.csv`, Variants B (behavior), C (fingerprint + behavior), and D (full pipeline) all report identical, perfect scores across test metrics:
- **Macro F1**: `1.0000`
- **ROC-AUC**: `1.0000`
- **PR-AUC**: `1.0000`
- **MCC**: `1.0000`
- **False Positive Rate at Recall 0.90**: `0.0000`

**Root Cause**: In `scripts/generate_synthetic_attacks.py`:
- 0-RTT replay attacks are generated with `zero_rtt_reset_flag = 1`, `zero_rtt_ratio > 0.60`, and `flow_duration < 0.15`.
- Migration attacks are generated with `rapid_migration_flag = 1` and `migration_count >= 5`.
- Benign sessions have `zero_rtt_reset_flag = 0`, `rapid_migration_flag = 0`, and `migration_count = 0`.

Because the injected attack signatures are completely disjoint and deterministic, any decision tree split on `rapid_migration_flag` or `zero_rtt_reset_flag` achieves instant, trivial linear separability. These perfect metrics reflect synthetic generator artifacts rather than real-world generalizability against evasive encrypted traffic.

### 5.4. The Variant D_fused Performance Collapse (F1 Macro = 0.0833)

In `reports/tables/ablation_metrics.csv`, while Variant D (Tier-1 XGBoost alone) achieved an F1 of 1.0000, **Variant D_fused** (Tier-1 + Tier-2 + Beta-Binomial Fusion) collapsed catastrophically:
- **F1 Macro**: `0.0833`
- **Precision Macro**: `0.0476`
- **Recall Macro**: `0.3333`
- **MCC**: `0.0000`

Our code audit identified two compound root causes:
1. **Mathematical Range Clamping**: Under default uninformative priors $\text{Beta}(1, 1)$, the confidence formula is:
   $$\text{Confidence} = \frac{1.0 + \text{Evidence}}{1.0 + 1.0 + 1.0} = \frac{1.0 + \text{Evidence}}{3.0}$$
   Since $\text{Evidence} \in [0.0, 1.0]$, confidence is bounded strictly within $[0.333, 0.667]$. It can never reach or exceed $0.70$.
2. **Class Index Permutation Mismatch**: In `src/ablation/run_ablation.py`:
   - Line 92 encodes ground-truth labels using `LabelEncoder()`, which sorts classes alphabetically:
     `0: benign`, `1: malicious`, `2: suspicious`.
   - Line 324 maps fused textual decisions back to integers using:
     `LABEL_CLASSES = ["benign", "suspicious", "malicious"]`
     resulting in: `0: benign`, `1: suspicious`, `2: malicious`.
   The integer mapping for `malicious` and `suspicious` was inadvertently inverted during fused metric computation, destroying class alignment and reducing macro F1 to near zero.

### 5.5. Decision Threshold Divergence

- **`docs/decisions.md` & `src/models/decision_policy.py` Defaults**:
  `suspicious_threshold = 0.30`, `malicious_threshold = 0.70`.
- **`config/config.yaml` Active Configuration**:
  `suspicious_threshold = 0.37`, `malicious_threshold = 0.48`.

The configuration file was specifically adjusted to accommodate the $[0.333, 0.667]$ confidence range of the uncalibrated Beta-Binomial layer, whereas the documentation and fallback code retained the original intended $0.30/0.70$ split.

### 5.6. Architectural Decoupling: Connection-Level Flow vs. Tumbling Window Baseline

The codebase contains two separate detection architectures that operate on different temporal abstractions:
1. **Connection-Level Pipeline** (`pipeline.py`, `tier1_xgboost.py`, `tier2_bgmm.py`): Ingests Zeek connection records, extracting a single 54-feature vector per completed flow (`uid`).
2. **Packet Tumbling Window Baseline** (`live_baseline.py`, `packet_window_features.py`): Ingests per-packet timestamps from TShark, grouping packets into 5-second tumbling windows to compute non-parametric statistics (Median/MAD) across 4 metrics.

These two subsystems do not share features, models, or state. They emit distinct sourcetypes to Splunk (`quicshield:alert` and `quicshield:baseline`), serving complementary operational roles in the SIEM dashboard.
