"""
QUIC Baseline & Anomaly Detection Experiment — scripts/run_quic_baseline_experiment.py

Runs an isolated baseline experiment on 5-second tumbling window features:
  1. Ingests packet data (tshark JSON export)
  2. Extracts observable window features (packet size, IAT, direction, rate, bytes/sec, variability)
  3. Fits robust non-parametric baseline statistics (Median and MAD) on normal traffic
  4. Evaluates a provisional 99th percentile threshold on validation/test traffic
  5. Computes detection rates, false positive rates, and threshold crossings
  6. Exports structured findings to reports/quic_baseline_report.md

Mandatory safeguards:
  - Completely isolated from the supervised 54-feature XGBoost model and weights
  - No alerts dispatched to Splunk
  - Baseline exceedance treated as an anomaly indicator, not proof of maliciousness
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

# Add src to pythonpath
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion.log_parser import parse_tshark_json
from features.packet_window_features import extract_packet_window_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("quic_baseline_experiment")


def find_tshark_binary() -> Path | None:
    """Find tshark executable from config or standard locations."""
    try:
        from config_loader import get_config, resolve_tshark_binary
        cfg_path = get_config().get("paths", {}).get("tshark_binary")
        resolved = resolve_tshark_binary(cfg_path)
        if resolved:
            return Path(resolved)
    except Exception:
        pass

    candidates = [
        Path(r"P:\wireshark\tshark.exe"),
        Path(r"C:\Program Files\Wireshark\tshark.exe"),
        Path(r"C:\Program Files (x86)\Wireshark\tshark.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c

    which_bin = shutil.which("tshark")
    if which_bin:
        return Path(which_bin)
    return None


def extract_pcap_to_json(pcap_path: Path, output_json: Path) -> Path:
    """Run tshark to export per-packet JSON from a PCAP file."""
    tshark_bin = find_tshark_binary()
    if not tshark_bin:
        raise FileNotFoundError(
            "tshark binary could not be found. Check paths.tshark_binary in config/config.yaml "
            "or ensure Wireshark/tshark is installed."
        )
    logger.info("Extracting packet fields from %s via %s...", pcap_path, tshark_bin)
    cmd = [
        str(tshark_bin),
        "-r", str(pcap_path),
        "-T", "json",
        "-e", "frame.number",
        "-e", "frame.time_epoch",
        "-e", "frame.len",
        "-e", "ip.src",
        "-e", "ip.dst",
        "-e", "udp.srcport",
        "-e", "udp.dstport",
        "-e", "quic.packet_number",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(res.stdout, encoding="utf-8")
    logger.info("Exported packet JSON to %s (%d bytes)", output_json, len(res.stdout))
    return output_json



def compute_robust_baseline(
    window_df: pd.DataFrame,
    features: list[str],
) -> dict[str, dict[str, float]]:
    """
    Compute robust location and scale (Median and MAD) for baseline features.
    """
    profile: dict[str, dict[str, float]] = {}
    for feat in features:
        if feat not in window_df.columns:
            continue
        vals = window_df[feat].dropna().values.astype(float)
        if len(vals) == 0:
            continue
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad < 1e-4:
            # When >50% of values are identical to the median, MAD collapses to 0.
            # Fall back to mean absolute deviation around the median, std dev, or 1.0.
            mean_ad = float(np.mean(np.abs(vals - med)))
            scale = mean_ad if mean_ad > 1e-4 else (float(np.std(vals)) or 1.0)
        else:
            scale = mad
        profile[feat] = {
            "median": med,
            "mad": mad,
            "scale": scale,
            "q95": float(np.percentile(vals, 95)),
            "q99": float(np.percentile(vals, 99)),
            "max": float(np.max(vals)),
        }
    return profile


def calculate_anomaly_scores(
    window_df: pd.DataFrame,
    profile: dict[str, dict[str, float]],
) -> pd.Series:
    """
    Calculate modified Z-score anomaly index for each window.
    Focuses on volume and rate surges: max positive deviation.
    """
    scores = pd.Series(0.0, index=window_df.index)
    for feat, stats in profile.items():
        if feat not in window_df.columns:
            continue
        vals = window_df[feat].fillna(stats["median"]).values.astype(float)
        # Modified Z-score: 0.6745 * (x - median) / scale
        scale = stats.get("scale", stats["mad"])
        z = 0.6745 * (vals - stats["median"]) / scale
        # Only upward surges are anomalous for traffic volume/rate
        pos_z = np.maximum(0.0, z)
        scores = np.maximum(scores, pos_z)
    return scores


def simulate_test_burst(
    normal_df: pd.DataFrame,
    burst_multiplier: float = 4.0,
    fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Simulate a controlled traffic increase on a fraction of windows for testing.
    """
    if normal_df.empty:
        return normal_df.copy(), pd.Series(dtype=bool)

    test_df = normal_df.copy()
    n_burst = max(1, int(len(test_df) * fraction)) if len(test_df) >= 2 else len(test_df)
    burst_indices = test_df.sample(n=n_burst, random_state=42).index
    is_anomaly = pd.Series(False, index=test_df.index)
    is_anomaly.loc[burst_indices] = True

    # Apply traffic surge to volume and packet count
    if "pw_bytes_per_second" in test_df.columns:
        test_df.loc[burst_indices, "pw_bytes_per_second"] *= burst_multiplier
    if "pw_pkt_count" in test_df.columns:
        test_df.loc[burst_indices, "pw_pkt_count"] = (
            test_df.loc[burst_indices, "pw_pkt_count"] * burst_multiplier
        ).astype(int)
    if "pw_bytes_total" in test_df.columns:
        test_df.loc[burst_indices, "pw_bytes_total"] *= burst_multiplier

    return test_df, is_anomaly


def run_experiment(
    baseline_path: Path | None = None,
    eval_path: Path | None = None,
    pcap_path: Path | None = None,
    eval_pcap_path: Path | None = None,
    window_seconds: float = 5.0,
    output_dir: Path = PROJECT_ROOT / "reports",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load baseline packet data from PCAP, JSON, or synthetic stream
    if pcap_path and pcap_path.exists():
        json_tmp = output_dir / "baseline_extracted_packets.json"
        extract_pcap_to_json(pcap_path, json_tmp)
        packet_df = parse_tshark_json(json_tmp)
    elif baseline_path and baseline_path.exists():
        logger.info("Loading baseline packets from %s", baseline_path)
        packet_df = parse_tshark_json(baseline_path)
    else:
        if baseline_path:
            logger.warning("Baseline file '%s' was not found on disk; falling back to synthetic demonstration.", baseline_path)
        elif pcap_path:
            logger.warning("PCAP file '%s' was not found on disk; falling back to synthetic demonstration.", pcap_path)
        else:
            logger.info("No baseline path provided; using synthetic normal QUIC stream for demonstration")

        # Generate 20 minutes of realistic background QUIC sessions
        rng = np.random.default_rng(42)
        n_pkts = 3000
        t0 = 1700000000.0
        times = t0 + np.sort(rng.uniform(0, 600, n_pkts))
        sizes = rng.choice([64, 1200, 1350], size=n_pkts, p=[0.2, 0.5, 0.3])
        directions = rng.choice(["orig", "resp"], size=n_pkts, p=[0.4, 0.6])
        uids = [f"uid_{i % 60}" for i in range(n_pkts)]
        packet_df = pd.DataFrame({
            "uid": uids,
            "ts": times,
            "frame_len": sizes,
            "direction": directions,
            "is_quic": True,
        })

    # 2. Extract 5-second tumbling window features (per_flow=False retains all time windows)
    logger.info("Extracting %s-second tumbling window features...", window_seconds)
    window_features = extract_packet_window_features(
        packet_df, window_seconds=window_seconds, per_flow=False
    )

    if window_features.empty:
        raise ValueError("No valid windows extracted from packet data.")

    # 3. Partition baseline: 70% fit, 30% normal validation
    n_total = len(window_features)
    if n_total == 1:
        fit_df = window_features.copy()
        val_normal_df = window_features.copy()
    else:
        n_fit = max(1, int(n_total * 0.70))
        if n_fit == n_total and n_total > 1:
            n_fit = n_total - 1
        fit_df = window_features.iloc[:n_fit]
        val_normal_df = window_features.iloc[n_fit:]

    core_features = ["pw_bytes_per_second", "pw_pkt_count", "pw_iat_mean_ms", "pw_pkt_size_cv"]
    profile = compute_robust_baseline(fit_df, core_features)

    # 4. Calibrate threshold on fitting set (99th percentile of modified Z-score)
    fit_scores = calculate_anomaly_scores(fit_df, profile)
    tau = float(np.percentile(fit_scores, 99.0))
    if tau < 3.0:
        tau = 3.0  # standard 3-MAD rule of thumb floor

    # 5. Evaluate on test data (either external pcap, json, or simulated surge)
    if eval_pcap_path and eval_pcap_path.exists():
        json_eval_tmp = output_dir / "eval_extracted_packets.json"
        extract_pcap_to_json(eval_pcap_path, json_eval_tmp)
        eval_packets = parse_tshark_json(json_eval_tmp)
        eval_windows = extract_packet_window_features(eval_packets, window_seconds=window_seconds)
        eval_scores = calculate_anomaly_scores(eval_windows, profile)
        ground_truth = None
    elif eval_path and eval_path.exists():
        logger.info("Evaluating on external capture: %s", eval_path)
        eval_packets = parse_tshark_json(eval_path)
        eval_windows = extract_packet_window_features(eval_packets, window_seconds=window_seconds)
        eval_scores = calculate_anomaly_scores(eval_windows, profile)
        ground_truth = None
    else:
        logger.info("Simulating controlled 4x traffic surge on 25% of validation windows...")
        eval_windows, ground_truth = simulate_test_burst(val_normal_df, burst_multiplier=4.0, fraction=0.25)
        eval_scores = calculate_anomaly_scores(eval_windows, profile)

    # 6. Performance metrics
    val_normal_scores = calculate_anomaly_scores(val_normal_df, profile)
    val_fp_count = int((val_normal_scores > tau).sum())
    val_fpr = val_fp_count / max(1, len(val_normal_df))

    tp, fp, fn, tn = 0, 0, 0, 0
    tpr = 0.0
    if ground_truth is not None:
        predicted_anom = eval_scores > tau
        tp = int((predicted_anom & ground_truth).sum())
        fp = int((predicted_anom & (~ground_truth)).sum())
        fn = int(((~predicted_anom) & ground_truth).sum())
        tn = int(((~predicted_anom) & (~ground_truth)).sum())
        tpr = tp / max(1, (tp + fn))

    # 7. Write Markdown Report
    report_file = output_dir / "quic_baseline_report.md"
    md = [
        "# QUICShield Live-QUIC Baseline Experiment Report",
        "",
        "## Summary Metrics",
        f"- **Window Length**: {window_seconds:.1f} seconds",
        f"- **Fitting Windows (Normal)**: {len(fit_df)}",
        f"- **Validation Windows (Normal)**: {len(val_normal_df)}",
        f"- **Provisional Anomaly Threshold (τ)**: {tau:.3f} (Modified Z-score)",
        f"- **False Positive Rate (Normal Validation)**: {val_fpr:.2%} ({val_fp_count}/{len(val_normal_df)})",
    ]

    if ground_truth is not None:
        md.extend([
            f"- **Detection Rate (Recall / TPR)**: {tpr:.2%} ({tp}/{tp+fn})",
            f"- **Test False Positives**: {fp}",
            f"- **Precision**: {(tp / max(1, tp + fp)):.2%}",
        ])

    md.extend([
        "",
        "## Baseline Feature Distribution (Normal Traffic Profile)",
        "| Feature | Median | MAD | 95th % | 99th % | Max |",
        "|---|---|---|---|---|---|",
    ])
    for feat, stats in profile.items():
        md.append(
            f"| `{feat}` | {stats['median']:.2f} | {stats['mad']:.2f} | "
            f"{stats['q95']:.2f} | {stats['q99']:.2f} | {stats['max']:.2f} |"
        )

    md.extend([
        "",
        "## Decision & Safety Safeguards",
        "- Supervised 54-feature XGBoost model untouched.",
        "- Splunk alerting was not activated (dry-run mode).",
        "- Baseline threshold crossings indicate statistical anomaly, not proof of malicious compromise.",
    ])

    report_content = "\n".join(md)
    report_file.write_text(report_content, encoding="utf-8")
    logger.info("Baseline report saved to: %s", report_file)

    return {
        "tau": tau,
        "val_fpr": val_fpr,
        "tpr": tpr,
        "report_path": str(report_file),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run QUIC Baseline Anomaly Experiment")
    parser.add_argument("--pcap", type=Path, default=None, help="Path to raw baseline .pcap capture")
    parser.add_argument("--baseline", type=Path, default=None, help="Path to baseline tshark JSON export")
    parser.add_argument("--eval-pcap", type=Path, default=None, help="Path to evaluation .pcap capture")
    parser.add_argument("--eval", type=Path, default=None, help="Path to evaluation tshark JSON export")
    parser.add_argument("--window", type=float, default=5.0, help="Window duration in seconds")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports", help="Output directory")
    args = parser.parse_args()

    results = run_experiment(
        baseline_path=args.baseline,
        eval_path=args.eval,
        pcap_path=args.pcap,
        eval_pcap_path=args.eval_pcap,
        window_seconds=args.window,
        output_dir=args.output,
    )
    print(f"\nExperiment complete. Threshold: {results['tau']:.3f} | Normal FPR: {results['val_fpr']:.2%}")

