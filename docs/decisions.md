# QUICShield AI — Design Decisions

> Auto-generated reference for the viva defense and any paper reviewers.
> Team: Parth, Nishant Sarathe, Vreha Jadhav | Mentor: Tejaswini Chavan

---

## §DATA — Dataset Strategy

### Why three sources?

A single dataset creates evaluation blind spots. We use:
1. **VisQUIC**: the only publicly available labeled QUIC traffic dataset. Provides
   ground truth for Tier-1 XGBoost precision/recall. Its limitation is that it may
   not represent org-specific traffic patterns.
2. **Self-captured pcaps**: proves the live monitoring path works end-to-end. Used
   to fit Tier-2 BGMM baselines (unsupervised — no labels needed). Captures real
   QUIC traffic from the team's own devices and browsers.
3. **Synthetic attack generator**: explicitly injects 0-RTT replay bursts and rapid
   connection-ID migration into benign sessions. All synthetic samples are labeled as
   such and clearly caveat-ed in reports. This is the only way to get positive
   examples for the QUIC-specific detectors since VisQUIC under-represents these
   attack classes.

### VisQUIC preprocessing
- Downloaded from the official repository/IEEE DataPort mirror.
- Rows with missing label are dropped.
- Feature names mapped to our registry via `docs/feature_dictionary.md`.
- Class distribution: see `reports/tables/class_distribution.csv`.

---

## §FINGERPRINT — JA3/JA4 Approximation

**Decision**: Use Zeek's ssl.log fields (version, cipher, curve, server_name,
next_protocol) to approximate JA3 and JA4 fingerprints.

**Rationale**: True JA3 requires the full ordered list of cipher suite IDs,
extension IDs, and supported-group IDs from the raw TLS ClientHello wire bytes.
Zeek ssl.log only exposes the negotiated cipher, not the full offered list. We
document this clearly:
- JA3 hash = MD5(version||chosen_cipher||curve). This will **not** match
  commercial JA3 databases exactly but captures stack identity sufficiently for
  relative comparison within our ablation study.
- JA4: similarly approximated. Noted in all paper tables as "Zeek-derived JA3/JA4".

A future improvement is to use a Zeek plugin that exposes the raw ClientHello bytes
or to use `tshark -T fields` with TLS dissector fields to extract the full list.

---

## §BEHAVIOR — IAT Approximation

**Decision**: Use aggregate conn.log stats for inter-arrival time; enrich with
per-packet timestamps when a packet.log is available.

**Rationale**: Zeek conn.log provides aggregate statistics per flow (duration,
total bytes, total packets) but not per-packet timestamps. True IAT statistics
require either:
(a) Zeek's `packet.log` (not enabled by default — see config/zeek_scripts/), or
(b) tshark per-packet JSON export.

When neither is available, we approximate:
- `iat_mean` = duration * 1000 / total_packets (ms)
- `iat_std` = iat_mean * 0.5 (conservative CV=0.5)
- `iat_skew` = 0.0

The `enrich_behavior_from_packet_log()` function in `behavior_features.py` replaces
these approximations with real per-packet IAT when a packet DataFrame is provided.

---

## §IMBALANCE — SMOTE vs. scale_pos_weight

**Decision**: Use SMOTE as the primary strategy; compare against scale_pos_weight
in the ablation study.

**Rationale**: 
- SMOTE generates synthetic minority-class samples, which helps the model see
  more diverse positive examples and generally improves recall without sacrificing
  precision as much as over-weighting.
- scale_pos_weight is simpler (no data generation) but can lead to overconfident
  predictions on low-confidence samples.
- Decision: whichever achieves higher macro F1 on the validation set in the Optuna
  search is reported. Default = SMOTE (config: `tier1.imbalance_strategy: "smote"`).

---

## §BGMM — Per-Org Design

**Decision**: One BGMM instance per organization/host-group, not one global model.

**Rationale**: The "local" tier is specifically designed to catch behavior that is
anomalous *for this organization* — not globally unusual. A connection to a cloud
provider at 3am might be normal for one org (they run batch jobs) but anomalous
for another (an SMB with no night-shift). A single global BGMM would lose this
per-org context. The trade-off is that orgs with fewer than 30 connections (see
`tier2.min_org_samples`) cannot have a meaningful per-org model; they fall back
to the global Tier-1 score only.

---

## §FUSION — Weighting Rationale

**Decision**: Fusion weights: Tier-1 (0.50), Tier-2 (0.35), QUIC flags (0.15).

**Rationale**: 
- Tier-1 XGBoost has explicit supervision and produces calibrated probabilities
  → given the highest weight.
- Tier-2 BGMM is unsupervised and its anomaly score has no calibrated meaning
  relative to a ground-truth malicious base rate → lower weight.
- QUIC-specific flags are binary and have limited nuance → smallest weight.
These weights are treated as hyperparameters and can be tuned via config.yaml
once analyst feedback accumulates.

---

## §THRESHOLDS — Default Values

**Decision**: suspicious_threshold=0.30, malicious_threshold=0.70.

**Rationale**: In a SOC context, it is preferable to alert too many suspicious
connections (analyst reviews them) than to miss malicious ones (false negatives
have higher cost). The 0.30/0.70 split provides:
- ~70% of the confidence range triggers at least "Suspicious" (high recall)
- The upper 30% is reserved for "Malicious" (reasonably precise)

These defaults are evaluated at multiple threshold pairs in the ablation study
(§7c FPR@R=0.90 metric). Analysts can tune via config.yaml.

---

## §SHAP — BGMM Approximation

**Decision**: Use permutation importance as a SHAP approximation for Tier-2 BGMM.

**Rationale**: TreeSHAP requires a tree-based model. Gaussian mixture models have
no native SHAP support. The permutation-importance approach (shuffle each feature,
measure mean increase in score deviation) provides a qualitatively useful but
mathematically approximate importance ranking. All reports label this explicitly
as "permutation importance (approx.)" to avoid misleading readers.

---

## §SYNTHETIC — Attack Generator Ethics

The synthetic attack generator (`scripts/generate_synthetic_attacks.py`) creates
traffic that mimics real attack patterns (0-RTT replay, rapid migration). It
operates only on loopback/isolated lab traffic and never on production networks.
All synthetic samples are clearly tagged `is_synthetic=True` in the dataset and
in every alert.

---

## §SHAP_GROUP — Feature Group Attribution in Ablation

The ablation study (§7) uses the feature registry's `group` tags to slice features.
This design ensures that no feature appears in multiple groups (enforced by
`test_features.py::TestFeatureRegistry::test_feature_names_unique`) and that the
group composition seen by Models A/B/C/D is identical to what is described in the
paper — there is no silent data leakage between groups.
