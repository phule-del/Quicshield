# QUICShield AI 🛡️

**Encrypted QUIC/HTTP-3 Traffic Fingerprinting for Intelligent Security Monitoring**

> Team: Parth, Nishant Sarathe, Vreha Jadhav | Mentor: Tejaswini Chavan, NMIMS  
> Capstone project — Review 2 ready

---

## Overview

QUICShield AI detects malicious and suspicious behavior inside **encrypted QUIC/HTTP-3**
traffic using only flow- and handshake-level metadata — **no TLS decryption required**.

The system ingests live or pcap-replayed QUIC traffic, extracts three families of features
(fingerprint, behavior, network-context), scores each connection through a two-tier model
(global XGBoost + local Bayesian GMM), fuses both tiers with a Beta-Binomial confidence
layer, explains every decision with SHAP, and emits structured alerts into Splunk.

---

## Architecture

```
Live QUIC Traffic (real-time monitoring)
        │
Zeek / TShark → QUIC metadata (packets, flows, handshakes)
        │
Feature Engineering (3 families: fingerprint / behavior / network_context)
        │
   ┌────┴─────┐
Tier 1: GLOBAL   Tier 2: LOCAL
XGBoost          Bayesian Gaussian Mixture Model (BGMM)
(known attacks)  (org-specific anomaly detection)
   └────┬─────┘
        │
Beta-Binomial Bayesian Confidence Scoring
        │
Final Decision: Benign / Suspicious / Malicious
        │
   ┌────┴──────┐
 SHAP        SIEM Alerts (JSON/CEF → Splunk)
```

---

## Quickstart

### Option A — Docker (recommended for reviewers)

```bash
git clone <repo>
cd quicshield-ai

# Copy and configure paths/secrets
cp config/config.yaml.example config/config.yaml
# Edit config.yaml — set SPLUNK_HEC_TOKEN, DATA_DIR, etc.

docker compose up -d
```

Splunk will be available at `http://localhost:8000` (admin/changeme).  
Alerts land automatically in the `quicshield` index.

### Option B — Local Python

```bash
conda env create -f environment.yml
conda activate quicshield

# OR
pip install -r requirements.txt

# Run end-to-end pipeline (dry-run, no live Splunk needed)
quicshield score --pcap data/raw_pcaps/sample.pcap
quicshield alert --dry-run
```

### CLI Commands

| Command | Description |
|---|---|
| `quicshield capture` | Live-capture QUIC traffic via tshark/Zeek |
| `quicshield extract-features` | Parse Zeek logs → feature DataFrame |
| `quicshield train --variant [A\|B\|C\|D\|full]` | Train a model variant |
| `quicshield run-ablation` | Run full ablation study (Models A–D) |
| `quicshield score --pcap <path>` | Score a pcap file end-to-end |
| `quicshield alert --dry-run` | Emit alerts to file instead of Splunk |

---

## Results Summary

See `reports/tables/ablation_metrics.csv` and `reports/ablation_writeup.md` for full numbers.

| Model | Features Used | F1 (macro) | ROC-AUC |
|---|---|---|---|
| A — Fingerprint only | fingerprint | — | — |
| B — Behavior only | behavior | — | — |
| C — Fingerprint + Behavior | fingerprint + behavior | — | — |
| D — Full Pipeline | all three groups | — | — |

> Numbers populated after `quicshield run-ablation`.

---

## Repository Structure

```
quicshield-ai/
├── config/config.yaml          # All paths and parameters
├── data/
│   ├── raw_pcaps/              # Input pcaps (.gitignored)
│   ├── zeek_logs/              # Zeek output
│   ├── processed/              # Feature-engineered data
│   └── external/visquic/       # VisQUIC dataset
├── src/
│   ├── ingestion/              # Zeek runner + log parser
│   ├── features/               # Feature modules + registry
│   ├── models/                 # Tier1, Tier2, fusion, policy
│   ├── explainability/         # SHAP
│   ├── alerting/               # JSON/CEF + Splunk HEC
│   ├── ablation/               # A/B/C/D study
│   ├── cli.py                  # CLI entry point
│   └── pipeline.py             # End-to-end orchestration
├── notebooks/eda.ipynb
├── tests/
├── reports/
│   ├── figures/                # All generated plots
│   ├── tables/                 # ablation_metrics.csv etc.
│   └── ablation_writeup.md
└── docs/
    ├── decisions.md
    ├── feature_dictionary.md
    └── splunk_dashboard.xml
```

---

## Dependencies

- Python 3.10+
- Zeek 6.x (see `TOOLS_TO_INSTALL.md`)
- tshark / Wireshark
- XGBoost, scikit-learn, imbalanced-learn
- Optuna (hyperparameter search)
- SHAP
- Click (CLI)
- See `requirements.txt` for full list

---

## License

MIT — see `LICENSE`
