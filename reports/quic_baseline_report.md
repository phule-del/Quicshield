# QUICShield Live-QUIC Baseline Experiment Report

## Summary Metrics
- **Window Length**: 5.0 seconds
- **Fitting Windows (Normal)**: 2100
- **Validation Windows (Normal)**: 900
- **Provisional Anomaly Threshold (τ)**: 3.000 (Modified Z-score)
- **False Positive Rate (Normal Validation)**: 0.00% (0/900)
- **Detection Rate (Recall / TPR)**: 76.44% (172/225)
- **Test False Positives**: 0
- **Precision**: 100.00%

## Baseline Feature Distribution (Normal Traffic Profile)
| Feature | Median | MAD | 95th % | 99th % | Max |
|---|---|---|---|---|---|
| `pw_bytes_per_second` | 240.00 | 0.00 | 270.00 | 270.00 | 270.00 |
| `pw_pkt_count` | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |

## Decision & Safety Safeguards
- Supervised 54-feature XGBoost model untouched.
- Splunk alerting was not activated (dry-run mode).
- Baseline threshold crossings indicate statistical anomaly, not proof of malicious compromise.