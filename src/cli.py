"""
QUICShield AI CLI — src/cli.py

Commands:
  quicshield capture            Live-capture QUIC traffic
  quicshield extract-features   Parse Zeek logs → feature parquet
  quicshield train              Train a model variant
  quicshield run-ablation       Run full ablation study (A/B/C/D)
  quicshield score              Score a pcap end-to-end
  quicshield alert              Emit alerts (--dry-run for demo)
  quicshield baseline-learn     Learn live-QUIC baseline from a pcap/JSON
  quicshield baseline-status    Show current baseline statistics
  quicshield baseline-evaluate  Compare new capture against the baseline
  quicshield baseline-demo      Controlled 4× traffic-surge anomaly demonstration
  quicshield feedback           Record analyst TP/FP feedback
  quicshield gen-dict           Generate docs/feature_dictionary.md

All parameters come from config/config.yaml.
Use --config to override the config file path.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import click

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

from config_loader import get_config, get_path, setup_logging, resolve_tshark_binary


@click.group()
@click.option(
    "--config",
    default=None,
    envvar="QUICSHIELD_CONFIG",
    help="Path to config.yaml (default: <repo>/config/config.yaml)",
    type=click.Path(exists=False),
)
@click.option("--debug", is_flag=True, default=False, help="Enable debug logging")
@click.pass_context
def main(ctx: click.Context, config: str | None, debug: bool) -> None:
    """QUICShield AI — Encrypted QUIC/HTTP-3 Traffic Fingerprinting."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config
    setup_logging(config)
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)


# ─────────────────────────────────────────────────────────────────────────────
@main.command()
@click.option("--interface", "-i", default=None, help="Network interface to capture on")
@click.option("--duration", "-d", default=60, show_default=True, help="Capture duration (seconds)")
@click.option("--output-pcap", "-o", default=None,
              help="Where to save the captured pcap (default: data/raw_pcaps/live_capture.pcap)")
@click.option("--use-docker-zeek", is_flag=True, default=True, show_default=True,
              help="Run Zeek inside Docker container (recommended on Windows; requires Docker)")
@click.pass_context
def capture(ctx: click.Context, interface: str | None, duration: int,
            output_pcap: str | None, use_docker_zeek: bool) -> None:
    """Live-capture QUIC traffic: tshark captures pcap, Zeek (Docker) produces logs.

    On Windows, Zeek is not available natively. This command always uses tshark
    to write a pcap first, then runs Zeek in the Docker container against it.

    Example:
        quicshield capture -i "Wi-Fi" -d 60
    """
    import platform
    import subprocess
    from ingestion.zeek_runner import ZeekRunner

    cfg = get_config(ctx.obj["config_path"])
    paths = cfg["paths"]

    iface = interface or cfg.get("zeek", {}).get("capture_interface", "eth0")
    try:
        tshark_bin = resolve_tshark_binary(paths.get("tshark_binary"))
    except FileNotFoundError as exc:
        click.echo(f"[ERROR] {exc}", err=True)
        sys.exit(1)

    pcap_path = output_pcap or str(
        Path(paths.get("raw_pcaps_dir", "data/raw_pcaps")) / "live_capture.pcap"
    )
    zeek_logs_dir = paths.get("zeek_logs_dir", "data/zeek_logs")
    on_windows = platform.system() == "Windows"

    click.echo(f"[1/3] Capturing QUIC traffic on interface '{iface}' for {duration}s ...")
    click.echo(f"      tshark binary : {tshark_bin}")
    click.echo(f"      output pcap   : {pcap_path}")

    # ── Step 1: Capture pcap with tshark (works natively on Windows) ──────────
    Path(pcap_path).parent.mkdir(parents=True, exist_ok=True)
    tshark_cmd = [
        tshark_bin,
        "-i", iface,
        "-a", f"duration:{duration}",
        "-f", "udp port 443",    # BPF filter — QUIC runs on UDP/443
        "-w", pcap_path,
        "-q",
    ]
    try:
        result = subprocess.run(tshark_cmd, capture_output=True, text=True, timeout=duration + 30)
        if result.returncode not in (0, 1):          # tshark exits 1 on graceful stop
            click.echo(f"[WARN] tshark exited with code {result.returncode}: {result.stderr[:300]}", err=True)
    except FileNotFoundError:
        click.echo(
            f"[ERROR] tshark not found at '{tshark_bin}'.\n"
            "  Install Wireshark/tshark and set paths.tshark_binary in config/config.yaml.",
            err=True,
        )
        sys.exit(1)
    except subprocess.TimeoutExpired:
        click.echo("[INFO] tshark capture timed out — this is normal, pcap is ready")

    if not Path(pcap_path).exists() or Path(pcap_path).stat().st_size == 0:
        click.echo(f"[ERROR] pcap file not created or empty: {pcap_path}", err=True)
        click.echo("  Check that the interface name is correct and tshark has capture permissions.", err=True)
        sys.exit(1)

    pcap_size_kb = Path(pcap_path).stat().st_size // 1024
    click.echo(f"      [OK] pcap captured ({pcap_size_kb} KB)")

    # ── Step 2: Run Zeek on the pcap ──────────────────────────────────────────
    click.echo(f"\n[2/3] Running Zeek on captured pcap ...")

    if use_docker_zeek or on_windows:
        # On Windows (or when explicitly requested), Zeek runs inside Docker.
        # Mount the local data/ directory so Zeek logs land on the host.
        click.echo("      Mode: Docker Zeek (container: quicshield_app)")
        abs_project = Path.cwd()
        abs_pcap = Path(pcap_path).resolve()

        # pcap path relative to /app inside the container (data/ is mounted)
        try:
            rel_pcap = abs_pcap.relative_to(abs_project)
            container_pcap = f"/app/{rel_pcap.as_posix()}"
        except ValueError:
            container_pcap = f"/app/{pcap_path}"

        docker_cmd = [
            "docker", "compose", "run", "--rm", "quicshield",
            "quicshield", "score", "--pcap", container_pcap,
        ]
        click.echo(f"      Running: {' '.join(docker_cmd)}")
        try:
            subprocess.run(docker_cmd, check=True)
        except subprocess.CalledProcessError as exc:
            click.echo(f"[ERROR] Docker Zeek run failed (exit {exc.returncode})", err=True)
            sys.exit(1)
        except FileNotFoundError:
            click.echo(
                "[ERROR] 'docker' not found — install Docker Desktop and ensure it is running.",
                err=True,
            )
            sys.exit(1)
        click.echo("      [OK] Zeek analysis complete (scored_results.csv updated)")
    else:
        # Native Zeek path — only reached on Linux/macOS with Zeek installed
        click.echo(f"      Mode: Native Zeek binary ({paths.get('zeek_binary', 'zeek')})")
        runner = ZeekRunner(
            zeek_binary=paths.get("zeek_binary", "zeek"),
            zeek_logs_dir=zeek_logs_dir,
        )
        log_dir = runner.run_on_pcap(pcap_path)
        click.echo(f"      [OK] Zeek logs written to: {log_dir}")
        click.echo(f"\n[3/3] Now run: quicshield extract-features && quicshield score")
        return

    # ── Step 3: Show what to do next ──────────────────────────────────────────
    click.echo(f"\n[3/3] Pipeline complete.")
    click.echo("      Next steps:")
    click.echo("        quicshield alert --dry-run             (verify alerts locally)")
    click.echo("        quicshield alert                       (send to Splunk)")



# ─────────────────────────────────────────────────────────────────────────────
@main.command("extract-features")
@click.option("--log-dir", "-l", default=None, help="Directory with Zeek logs (overrides config)")
@click.option("--output", "-o", default=None, help="Output parquet file path")
@click.option("--gen-dict", is_flag=True, default=False, help="Also regenerate docs/feature_dictionary.md")
@click.pass_context
def extract_features(ctx: click.Context, log_dir: str | None, output: str | None, gen_dict: bool) -> None:
    """Parse Zeek logs → feature-engineered parquet/CSV."""
    from pipeline import QUICShieldPipeline
    cfg = get_config(ctx.obj["config_path"])
    paths = cfg["paths"]

    zeek_dir = log_dir or paths.get("zeek_logs_dir", "data/zeek_logs")
    out_path = output or str(Path(paths.get("processed_dir", "data/processed")) / "features.parquet")

    pipeline = QUICShieldPipeline(ctx.obj["config_path"])
    feature_df = pipeline.extract_features(zeek_dir)

    if feature_df.empty:
        click.echo("⚠ No features extracted — check Zeek log directory", err=True)
        sys.exit(1)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_parquet(out_path, index=True)
    click.echo(f"✓ Features saved: {out_path} ({len(feature_df)} connections, {len(feature_df.columns)} features)")

    if gen_dict:
        from features.feature_registry import generate_feature_dictionary_md
        md = generate_feature_dictionary_md()
        dict_path = Path(paths.get("feature_dictionary", "docs/feature_dictionary.md"))
        dict_path.parent.mkdir(parents=True, exist_ok=True)
        dict_path.write_text(md)
        click.echo(f"✓ Feature dictionary written to: {dict_path}")


# ─────────────────────────────────────────────────────────────────────────────
@main.command()
@click.option("--variant", "-v", default="full",
              type=click.Choice(["A", "B", "C", "D", "full"]),
              show_default=True,
              help="Model variant to train")
@click.option("--features", "-f", default=None, help="Path to feature parquet file")
@click.option("--labels", "-y", default=None, help="Path to labels CSV/parquet file")
@click.pass_context
def train(ctx: click.Context, variant: str, features: str | None, labels: str | None) -> None:
    """Train a model variant (A/B/C/D/full)."""
    import numpy as np
    import pandas as pd
    from models.tier1_xgboost import Tier1XGBoost

    cfg = get_config(ctx.obj["config_path"])
    paths = cfg["paths"]

    feat_path = features or str(Path(paths.get("processed_dir", "data/processed")) / "features.parquet")
    label_path = labels or str(Path(paths.get("processed_dir", "data/processed")) / "labels.csv")

    click.echo(f"Loading features from: {feat_path}")
    feature_df = pd.read_parquet(feat_path)

    click.echo(f"Loading labels from: {label_path}")
    try:
        labels_df = pd.read_csv(label_path)
        y = labels_df["label"].values
    except Exception as e:
        click.echo(f"⚠ Could not load labels: {e}", err=True)
        sys.exit(1)

    from ablation.run_ablation import VARIANTS, _get_variant_features, _encode_labels, load_and_split_data

    if variant == "full":
        variant = "D"

    click.echo(f"Training Model {variant} (groups: {VARIANTS[variant]})")
    X_v = _get_variant_features(variant, feature_df)
    y_enc = _encode_labels(y)

    split = load_and_split_data(cfg, X_v, y_enc)
    model = Tier1XGBoost(cfg)
    result = model.train(split["X_train"], split["y_train"], split["X_val"], split["y_val"])

    click.echo(f"✓ Training complete | Best CV F1: {result['best_cv_f1']:.4f}")

    model_dir = Path(paths.get("models_dir", "data/processed/models"))
    model.save(
        model_dir / f"tier1_{'variant_' + variant if variant != 'D' else 'xgboost'}.json",
        calibrated_path=model_dir / f"tier1_{'variant_' + variant if variant != 'D' else 'xgboost'}_calibrated.pkl",
    )
    click.echo(f"✓ Model saved to {model_dir}")


# ─────────────────────────────────────────────────────────────────────────────
@main.command("run-ablation")
@click.option("--features", "-f", default=None, help="Path to feature parquet file")
@click.option("--labels", "-y", default=None, help="Path to labels CSV file")
@click.pass_context
def run_ablation(ctx: click.Context, features: str | None, labels: str | None) -> None:
    """Run full ablation study — trains Models A/B/C/D and generates all 7 plots."""
    import pandas as pd
    import numpy as np
    from ablation.run_ablation import run_ablation as _run_ablation, _encode_labels
    from ablation.ablation_report import generate_all_reports

    cfg = get_config(ctx.obj["config_path"])
    paths = cfg["paths"]

    feat_path = features or str(Path(paths.get("processed_dir", "data/processed")) / "features.parquet")
    label_path = labels or str(Path(paths.get("processed_dir", "data/processed")) / "labels.csv")

    click.echo("Loading feature data...")
    feature_df = pd.read_parquet(feat_path)
    labels_df = pd.read_csv(label_path)
    y = _encode_labels(labels_df["label"].values)

    click.echo("Running ablation study (this may take 15-30 min with full Optuna search)...")
    metrics_df, variant_artifacts = _run_ablation(cfg, feature_df, y)

    click.echo("Generating all plots and tables...")
    generate_all_reports(cfg, metrics_df, variant_artifacts, feature_df)

    click.echo(f"\n✓ Ablation complete!")
    click.echo(f"  Metrics: {paths.get('reports_tables')}/ablation_metrics.csv")
    click.echo(f"  Figures: {paths.get('reports_figures')}/")
    click.echo(f"  Writeup: {paths.get('reports_dir')}/ablation_writeup.md")


# ─────────────────────────────────────────────────────────────────────────────
@main.command()
@click.option("--pcap", "-p", required=False, default=None, help="Path to pcap file to score")
@click.option("--features", "-f", default=None, help="Path to pre-extracted feature parquet")
@click.option("--output", "-o", default="reports/scored_results.csv", show_default=True,
              help="Where to save scored results CSV")
@click.option("--dry-run", is_flag=True, default=False, help="Don't send alerts to Splunk")
@click.pass_context
def score(ctx: click.Context, pcap: str | None, features: str | None, output: str, dry_run: bool) -> None:
    """Score a pcap file or pre-extracted features end-to-end."""
    from pipeline import QUICShieldPipeline
    import pandas as pd

    pipeline = QUICShieldPipeline(ctx.obj["config_path"], dry_run=dry_run)
    pipeline.load_models()

    if pcap:
        click.echo(f"Scoring pcap: {pcap}")
        results = pipeline.run(pcap, output_alerts=True)
    elif features:
        click.echo(f"Scoring pre-extracted features: {features}")
        feature_df = pd.read_parquet(features)
        results = pipeline.score(feature_df)
    else:
        click.echo("[!] Provide --pcap or --features", err=True)
        sys.exit(1)

    if not results.empty:
        counts = results["decision"].value_counts()
        click.echo("\n" + "-" * 20 + " Score Results " + "-" * 20)
        for dec, cnt in counts.items():
            click.echo(f"  {dec}: {cnt}")
        click.echo("-" * 55)
        # Save results so `alert --input-scores` can read them
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(out_path, index=False)
        click.echo(f"[OK] Results saved to: {out_path}")
        click.echo(f"     Next: quicshield alert --input-scores {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
@main.command()
@click.option("--dry-run", is_flag=True, default=True, show_default=True,
              help="Write alerts to file instead of Splunk")
@click.option("--input-scores", "-i", default=None,
              help="Path to scored results CSV (output of `quicshield score`)")
@click.pass_context
def alert(ctx: click.Context, dry_run: bool, input_scores: str | None) -> None:
    """Emit alerts from scored results to Splunk (or dry-run JSONL file)."""
    import pandas as pd
    from alerting.alert_schema import make_alert
    from alerting.splunk_hec_client import SplunkHECClient

    cfg = get_config(ctx.obj["config_path"])
    client = SplunkHECClient.from_config(cfg, dry_run=dry_run)

    if dry_run:
        out = cfg['paths'].get('alerts_sample', 'reports/alerts_sample.jsonl')
        click.echo(f"Dry-run mode -- alerts will be written to: {out}")

    if not input_scores:
        # Default: look for the output of `quicshield score`
        default_csv = Path("reports/scored_results.csv")
        if default_csv.exists():
            input_scores = str(default_csv)
            click.echo(f"Using default scored results: {default_csv}")
        else:
            click.echo("No input scores provided and reports/scored_results.csv not found.", err=True)
            click.echo("Run `quicshield score --features data/processed/features.parquet` first.", err=True)
            sys.exit(1)

    # Read scored results — must be CSV (output of quicshield score)
    try:
        scores = pd.read_csv(input_scores)
    except Exception as exc:
        click.echo(f"Failed to read input scores from {input_scores}: {exc}", err=True)
        sys.exit(1)

    sent = 0
    skipped = 0
    for _, row in scores.iterrows():
        decision = str(row.get("decision", "Benign"))
        if decision in ("Suspicious", "Malicious"):
            try:
                alert_obj = make_alert(
                    conn_id=str(row.get("uid", "")),
                    src_ip=str(row.get("src_ip", "")),
                    dst_ip=str(row.get("dst_ip", "")),
                    src_port=int(float(row.get("src_port", 0))),
                    dst_port=int(float(row.get("dst_port", 443))),
                    sni=str(row.get("sni", "")),
                    decision=decision,
                    confidence=float(row.get("confidence", 0.0)),
                    tier1_score=float(row.get("tier1_score", 0.0)),
                    tier2_score=float(row.get("tier2_score", 0.0)),
                    quic_migration_flag=int(float(row.get("quic_migration_flag", 0))),
                    quic_zero_rtt_flag=int(float(row.get("quic_zero_rtt_flag", 0))),
                )
                if client.send_alert(alert_obj.to_dict()):
                    sent += 1
            except Exception as exc:
                skipped += 1
                continue
        else:
            skipped += 1

    click.echo(f"Alerts emitted: {sent} | Benign skipped: {skipped}")


# ─────────────────────────────────────────────────────────────────────────────
@main.command("baseline-learn")
@click.option("--pcap", "-p", default=None, type=click.Path(exists=False),
              help="Path to .pcap file for baseline learning. tshark must be available.")
@click.option("--json", "json_path", default=None, type=click.Path(exists=False),
              help="Path to a pre-exported tshark -T json file (skips tshark re-export).")
@click.option("--window", "-w", default=5.0, show_default=True,
              help="Tumbling window length in seconds.")
@click.option("--force", is_flag=True, default=False,
              help="Overwrite existing baseline without prompting.")
@click.pass_context
def baseline_learn(ctx: click.Context, pcap: str | None, json_path: str | None,
                   window: float, force: bool) -> None:
    """Learn a live-QUIC traffic baseline from a pcap or tshark JSON export.

    The baseline captures normal 5-second window statistics (packet rate,
    bytes/sec, IAT, packet-size variability) using a Median+MAD robust profile.
    At least 10 windows are recommended; fewer will work but are flagged.

    Example:
        quicshield baseline-learn --pcap data/raw_pcaps/live_capture.pcap
        quicshield baseline-learn --json data/raw_pcaps/packets.json
    """
    from ingestion.log_parser import parse_tshark_json
    from models.live_baseline import LiveBaselineDetector

    cfg = get_config(ctx.obj["config_path"])
    paths = cfg["paths"]

    # Resolve packet data
    packet_df = None
    if json_path and Path(json_path).exists():
        click.echo(f"[1/2] Loading packet data from JSON: {json_path}")
        try:
            packet_df = parse_tshark_json(json_path)
        except Exception as exc:
            click.echo(f"[ERROR] Failed to parse JSON: {exc}", err=True)
            sys.exit(1)
    elif pcap and Path(pcap).exists():
        import subprocess, tempfile
        try:
            tshark_bin = resolve_tshark_binary(paths.get("tshark_binary"))
        except FileNotFoundError as exc:
            click.echo(f"[ERROR] {exc}", err=True)
            sys.exit(1)

        click.echo(f"[1/2] Exporting packets from pcap via tshark: {pcap}")
        click.echo(f"      Using tshark binary: {tshark_bin}")
        tmp_json = Path(paths.get("processed_dir", "data/processed")) / "baseline_packets.json"
        tmp_json.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            tshark_bin, "-r", pcap, "-T", "json",
            "-e", "frame.number", "-e", "frame.time_epoch", "-e", "frame.len",
            "-e", "ip.src", "-e", "ip.dst",
            "-e", "udp.srcport", "-e", "udp.dstport",
            "-e", "quic.packet_number",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            tmp_json.write_text(res.stdout, encoding="utf-8")
            click.echo(f"      tshark export → {tmp_json}")
            packet_df = parse_tshark_json(tmp_json)
        except FileNotFoundError:
            click.echo(f"[ERROR] tshark not found at '{tshark_bin}'. "
                       "Ensure tshark is installed inside the Docker container (/usr/bin/tshark) "
                       "or set paths.tshark_binary in config/config.yaml.", err=True)
            sys.exit(1)
        except subprocess.CalledProcessError as exc:
            click.echo(f"[ERROR] tshark export failed (exit code {exc.returncode}): {exc.stderr[:300]}", err=True)
            sys.exit(1)
        except Exception as exc:
            click.echo(f"[ERROR] Packet extraction failed: {exc}", err=True)
            sys.exit(1)
    elif pcap:
        click.echo(f"[ERROR] pcap not found: {pcap}", err=True)
        sys.exit(1)
    elif json_path:
        click.echo(f"[ERROR] JSON file not found: {json_path}", err=True)
        sys.exit(1)
    else:
        click.echo("[ERROR] Provide --pcap or --json", err=True)
        sys.exit(1)

    if packet_df is None or packet_df.empty:
        click.echo("[ERROR] No packets parsed — check the input file.", err=True)
        sys.exit(1)

    click.echo(f"      Parsed {len(packet_df)} packets")
    click.echo(f"[2/2] Fitting baseline (window={window}s) …")

    detector = LiveBaselineDetector(cfg)
    try:
        result = detector.learn(packet_df, window_seconds=window, force=force)
    except Exception as exc:
        click.echo(f"[ERROR] Baseline learning failed: {exc}", err=True)
        sys.exit(1)

    click.echo("\n" + "─" * 50 + " Baseline Summary " + "─" * 50)
    click.echo(f"  Windows fitted       : {result['n_fit_windows']}")
    click.echo(f"  Sufficient           : {'YES' if result['is_sufficient'] else 'NO — need ' + str(result['min_required_windows']) + ' windows minimum'}")
    click.echo(f"  Anomaly threshold τ  : {result['threshold']:.4f} (Modified Z-score)")
    click.echo(f"  Window size          : {result['window_seconds']:.1f} s")
    click.echo(f"  Learned at           : {result['learned_at']}")
    click.echo(f"  Saved to             : {result['state_path']}")
    click.echo("\n  Feature profiles:")
    for feat, stats in result["profile_summary"].items():
        click.echo(f"    {feat:35s}  median={stats['median']:.2f}  MAD={stats['mad']:.2f}  "
                   f"q95={stats['q95']:.2f}  q99={stats['q99']:.2f}")
    click.echo("─" * 118)
    if not result["is_sufficient"]:
        click.echo("  ⚠ INSUFFICIENT DATA — collect more normal traffic before relying on anomaly scores")


# ─────────────────────────────────────────────────────────────────────────────
@main.command("baseline-status")
@click.pass_context
def baseline_status(ctx: click.Context) -> None:
    """Show current baseline statistics and readiness."""
    from models.live_baseline import LiveBaselineDetector
    cfg = get_config(ctx.obj["config_path"])
    detector = LiveBaselineDetector(cfg)
    st = detector.status()

    click.echo("\n" + "═" * 60 + " QUICShield Live Baseline Status " + "═" * 60)
    click.echo(f"  State file      : {st['state_path']}")
    click.echo(f"  Learned at      : {st['learned_at'] or 'not yet learned'}")
    click.echo(f"  Version         : {st['baseline_version']}")
    click.echo(f"  Windows fitted  : {st['n_fit_windows']} (minimum recommended: {st['min_required_windows']})")
    click.echo(f"  Sufficient      : {'YES ✓' if st['is_sufficient'] else 'NO ✗'}")
    click.echo(f"  Threshold τ     : {st['threshold']:.4f}")
    click.echo(f"  Window size     : {st['window_seconds']:.1f} s")

    if st["profile_summary"]:
        click.echo("\n  Feature profiles:")
        click.echo(f"  {'Feature':<35}  {'Median':>10}  {'MAD':>10}  {'q95':>10}  {'q99':>10}")
        click.echo("  " + "-" * 80)
        for feat, stats in st["profile_summary"].items():
            click.echo(f"  {feat:<35}  {stats['median']:>10.2f}  {stats['mad']:>10.2f}  "
                       f"{stats['q95']:>10.2f}  {stats['q99']:>10.2f}")
    else:
        click.echo("  No baseline profile learned yet.")
        click.echo("  Run: quicshield baseline-learn --pcap <path>")
    click.echo("═" * 153)


# ─────────────────────────────────────────────────────────────────────────────
@main.command("baseline-evaluate")
@click.option("--pcap", "-p", default=None, type=click.Path(exists=False),
              help="Path to .pcap file to evaluate against the baseline.")
@click.option("--json", "json_path", default=None, type=click.Path(exists=False),
              help="Path to a tshark -T json export to evaluate.")
@click.option("--output", "-o", default=None,
              help="Save evaluation results to CSV (default: reports/baseline_eval.csv).")
@click.option("--send-to-splunk", is_flag=True, default=False,
              help="Send window-level results to Splunk HEC as sourcetype=quicshield:baseline.")
@click.option("--dry-run", is_flag=True, default=False,
              help="With --send-to-splunk: write to alerts_sample.jsonl instead of Splunk.")
@click.pass_context
def baseline_evaluate(ctx: click.Context, pcap: str | None, json_path: str | None,
                      output: str | None, send_to_splunk: bool, dry_run: bool) -> None:
    """Compare new live QUIC traffic against the learned baseline.

    Anomalous windows are printed with their anomaly score and the specific
    features that exceeded the baseline threshold.

    Example:
        quicshield baseline-evaluate --pcap data/raw_pcaps/live_capture.pcap
    """
    import subprocess
    from ingestion.log_parser import parse_tshark_json
    from models.live_baseline import LiveBaselineDetector

    cfg = get_config(ctx.obj["config_path"])
    paths = cfg["paths"]

    # Resolve packet data (same logic as baseline-learn)
    packet_df = None
    if json_path and Path(json_path).exists():
        try:
            packet_df = parse_tshark_json(json_path)
        except Exception as exc:
            click.echo(f"[ERROR] Failed to parse JSON: {exc}", err=True)
            sys.exit(1)
    elif pcap and Path(pcap).exists():
        try:
            tshark_bin = resolve_tshark_binary(paths.get("tshark_binary"))
        except FileNotFoundError as exc:
            click.echo(f"[ERROR] {exc}", err=True)
            sys.exit(1)

        tmp_json = Path(paths.get("processed_dir", "data/processed")) / "eval_packets.json"
        tmp_json.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            tshark_bin, "-r", pcap, "-T", "json",
            "-e", "frame.number", "-e", "frame.time_epoch", "-e", "frame.len",
            "-e", "ip.src", "-e", "ip.dst",
            "-e", "udp.srcport", "-e", "udp.dstport",
            "-e", "quic.packet_number",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            tmp_json.write_text(res.stdout, encoding="utf-8")
            packet_df = parse_tshark_json(tmp_json)
        except FileNotFoundError:
            click.echo(f"[ERROR] tshark not found at '{tshark_bin}'. "
                       "Ensure tshark is installed inside the Docker container (/usr/bin/tshark) "
                       "or set paths.tshark_binary in config/config.yaml.", err=True)
            sys.exit(1)
        except subprocess.CalledProcessError as exc:
            click.echo(f"[ERROR] tshark export failed (exit code {exc.returncode}): {exc.stderr[:300]}", err=True)
            sys.exit(1)
        except Exception as exc:
            click.echo(f"[ERROR] tshark export failed: {exc}", err=True)
            sys.exit(1)
    else:
        click.echo("[ERROR] Provide --pcap or --json", err=True)
        sys.exit(1)

    if packet_df is None or packet_df.empty:
        click.echo("[ERROR] No packets parsed.", err=True)
        sys.exit(1)

    detector = LiveBaselineDetector(cfg)
    try:
        eval_df = detector.evaluate(packet_df)
    except RuntimeError as exc:
        click.echo(f"[ERROR] {exc}", err=True)
        sys.exit(1)
    except Exception as exc:
        click.echo(f"[ERROR] Evaluation failed: {exc}", err=True)
        sys.exit(1)

    if eval_df.empty:
        click.echo("No windows extracted from evaluation traffic.")
        return

    n_total = len(eval_df)
    n_anom = int(eval_df["is_anomaly"].sum())
    threshold = eval_df["threshold"].iloc[0]

    click.echo("\n" + "─" * 50 + " Baseline Evaluation " + "─" * 50)
    click.echo(f"  Total windows    : {n_total}")
    click.echo(f"  Anomalous windows: {n_anom} ({100.0 * n_anom / max(1, n_total):.1f}%)")
    click.echo(f"  Threshold τ      : {threshold:.4f}")
    click.echo()

    if n_anom > 0:
        anom_df = eval_df[eval_df["is_anomaly"]].copy()
        click.echo(f"  {'Window ID':<30}  {'Score':>8}  {'Exceeded Features'}")
        click.echo("  " + "-" * 100)
        for wid, row in anom_df.head(20).iterrows():
            click.echo(f"  {str(wid):<30}  {row['anomaly_score']:>8.3f}  {row['exceeded_features']}")
        if len(anom_df) > 20:
            click.echo(f"  … and {len(anom_df) - 20} more anomalous windows")
    else:
        click.echo("  ✓ No anomalous windows detected — traffic matches baseline behaviour")

    click.echo("─" * 121)

    # Save results
    out_path = Path(output or paths.get("reports_dir", "reports")) / "baseline_eval.csv" \
        if not output else Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(out_path)
    click.echo(f"  Results saved to: {out_path}")

    # Optionally send to Splunk
    if send_to_splunk:
        from alerting.splunk_hec_client import SplunkHECClient
        import math
        client = SplunkHECClient.from_config(cfg, dry_run=dry_run)
        sent = 0
        baseline_sourcetype = cfg.get("alerting", {}).get(
            "splunk_baseline_sourcetype", "quicshield:baseline"
        )
        for wid, row in eval_df.iterrows():
            event = {k: (None if (isinstance(v, float) and math.isnan(v)) else v)
                     for k, v in row.items()}
            event["window_id"] = str(wid)
            if client.send_event(event, sourcetype=baseline_sourcetype):
                sent += 1
        click.echo(f"  Splunk events sent: {sent}/{len(eval_df)} (sourcetype={baseline_sourcetype})")


# ─────────────────────────────────────────────────────────────────────────────
@main.command("baseline-demo")
@click.option("--pcap", "-p", default=None, type=click.Path(exists=False),
              help="Baseline .pcap to learn from AND test against (with synthetic surge).")
@click.option("--json", "json_path", default=None, type=click.Path(exists=False),
              help="Pre-exported tshark JSON to use instead of --pcap.")
@click.option("--burst-multiplier", default=4.0, show_default=True,
              help="Traffic surge multiplier applied to 25%% of validation windows.")
@click.option("--window", "-w", default=5.0, show_default=True,
              help="Tumbling window length in seconds.")
@click.pass_context
def baseline_demo(ctx: click.Context, pcap: str | None, json_path: str | None,
                  burst_multiplier: float, window: float) -> None:
    """Run a bounded, controlled anomaly demonstration.

    Uses actual captured traffic. Applies a synthetic traffic surge
    (default 4×) to 25%% of validation windows to demonstrate anomaly detection.
    This operates entirely locally — no external traffic is generated.

    All results are printed to terminal and saved to reports/baseline_demo_results.csv.

    Example:
        quicshield baseline-demo --pcap data/raw_pcaps/live_capture.pcap
        quicshield baseline-demo --pcap data/raw_pcaps/live_capture.pcap --burst-multiplier 6
    """
    import subprocess
    from ingestion.log_parser import parse_tshark_json
    from features.packet_window_features import extract_packet_window_features
    from models.live_baseline import LiveBaselineDetector, _BASELINE_FEATURES, _ANOMALY_THRESHOLD_FLOOR
    import numpy as np
    import pandas as pd

    cfg = get_config(ctx.obj["config_path"])
    paths = cfg["paths"]

    # Load packet data
    packet_df = None
    if json_path and Path(json_path).exists():
        try:
            packet_df = parse_tshark_json(json_path)
        except Exception as exc:
            click.echo(f"[ERROR] Failed to parse JSON: {exc}", err=True)
            sys.exit(1)
    elif pcap and Path(pcap).exists():
        try:
            tshark_bin = resolve_tshark_binary(paths.get("tshark_binary"))
        except FileNotFoundError as exc:
            click.echo(f"[ERROR] {exc}", err=True)
            sys.exit(1)

        tmp_json = Path(paths.get("processed_dir", "data/processed")) / "demo_packets.json"
        tmp_json.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            tshark_bin, "-r", pcap, "-T", "json",
            "-e", "frame.number", "-e", "frame.time_epoch", "-e", "frame.len",
            "-e", "ip.src", "-e", "ip.dst",
            "-e", "udp.srcport", "-e", "udp.dstport",
            "-e", "quic.packet_number",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            tmp_json.write_text(res.stdout, encoding="utf-8")
            packet_df = parse_tshark_json(tmp_json)
        except FileNotFoundError:
            click.echo(f"[ERROR] tshark not found at '{tshark_bin}'. "
                       "Ensure tshark is installed inside the Docker container (/usr/bin/tshark) "
                       "or set paths.tshark_binary in config/config.yaml.", err=True)
            sys.exit(1)
        except subprocess.CalledProcessError as exc:
            click.echo(f"[ERROR] tshark export failed (exit code {exc.returncode}): {exc.stderr[:300]}", err=True)
            sys.exit(1)
        except Exception as exc:
            click.echo(f"[ERROR] tshark export failed: {exc}", err=True)
            sys.exit(1)
    else:
        # No real data available — use synthetic normal QUIC stream
        click.echo("[INFO] No input file provided. Using synthetic QUIC stream for demonstration.")
        rng = np.random.default_rng(42)
        n_pkts = 3000
        t0 = 1700000000.0
        times = t0 + np.sort(rng.uniform(0, 600, n_pkts))
        sizes = rng.choice([64, 1200, 1350], size=n_pkts, p=[0.2, 0.5, 0.3])
        directions = rng.choice(["orig", "resp"], size=n_pkts, p=[0.4, 0.6])
        uids = [f"uid_{i % 60}" for i in range(n_pkts)]
        packet_df = pd.DataFrame({
            "uid": uids, "ts": times, "frame_len": sizes,
            "direction": directions, "is_quic": True,
        })
        click.echo(f"      Generated {len(packet_df)} synthetic packets")

    click.echo(f"\n[1/4] Extracting {window:.1f}-second windows from {len(packet_df)} packets…")
    window_df = extract_packet_window_features(packet_df, window_seconds=window, per_flow=False)
    if window_df.empty:
        click.echo("[ERROR] No windows extracted from input.", err=True)
        sys.exit(1)

    click.echo(f"      {len(window_df)} windows extracted")

    # Split: 70 % fit, 30 % validate
    n_total = len(window_df)
    n_fit = max(1, int(n_total * 0.70))
    if n_fit == n_total and n_total > 1:
        n_fit = n_total - 1
    fit_df = window_df.iloc[:n_fit].copy()
    val_df = window_df.iloc[n_fit:].copy() if n_total > n_fit else window_df.copy()

    click.echo(f"[2/4] Fitting baseline on {n_fit} normal windows…")
    # Instantiate isolated detector with load_state=False to avoid loading or mutating the saved baseline state
    detector = LiveBaselineDetector(cfg, load_state=False)
    from models.live_baseline import _BASELINE_FEATURES
    profile = detector._compute_robust_profile(fit_df)
    fit_scores_arr = detector._score_windows(fit_df)
    raw_tau = float(np.percentile(fit_scores_arr, 99.0)) if len(fit_scores_arr) else 0.0
    tau = max(_ANOMALY_THRESHOLD_FLOOR, raw_tau)
    click.echo(f"      Anomaly threshold τ = {tau:.4f}")

    # Set in-memory baseline state on the detector
    detector._profile = profile
    detector._threshold = tau
    detector._n_fit_windows = n_fit
    detector._is_sufficient = n_fit >= 10
    detector._window_seconds = window

    # ── Step 3: Inject traffic surge at packet level ─────────────────────────
    click.echo(f"[3/4] Applying {burst_multiplier:.1f}× traffic surge to 25% of {len(val_df)} validation windows…")
    n_burst = max(1, int(len(val_df) * 0.25)) if len(val_df) >= 2 else len(val_df)
    rng2 = np.random.default_rng(99)
    burst_indices = list(rng2.choice(val_df.index, size=n_burst, replace=False))
    is_anomaly_gt = pd.Series(False, index=val_df.index)
    is_anomaly_gt.loc[burst_indices] = True

    # Identify which window bucket each packet in packet_df belongs to
    df_pkts = packet_df.copy()
    t_min_s = df_pkts.groupby("uid")["ts"].transform("min")
    pkt_bucket = ((df_pkts["ts"] - t_min_s) / window).astype(int)
    pkt_wid = df_pkts["uid"].astype(str) + "_w" + pkt_bucket.astype(str)
    df_pkts["_window_id"] = pkt_wid

    # Identify packets belonging to the surge windows
    burst_mask = df_pkts["_window_id"].isin(set(burst_indices))
    burst_pkts = df_pkts[burst_mask].copy()

    # Create surge by injecting additional packets into the burst windows
    # (multiplier M: replicate packets M-1 times with small bounded offsets within window)
    extra_pkts_list = []
    n_replicas = max(1, int(round(burst_multiplier)) - 1)
    if not burst_pkts.empty and n_replicas > 0:
        for rep_idx in range(1, n_replicas + 1):
            rep = burst_pkts.copy()
            w_start = t_min_s[burst_mask] + pkt_bucket[burst_mask] * window
            offset = rep_idx * (window / ((n_replicas + 1) * 5.0))
            rep["ts"] = w_start + ((rep["ts"] - w_start + offset) % (window * 0.999))
            extra_pkts_list.append(rep)

    if extra_pkts_list:
        test_df = pd.concat([df_pkts] + extra_pkts_list, ignore_index=True)
    else:
        test_df = df_pkts.copy()

    # Ensure required packet-level schema with valid types and consistent semantics
    test_df["ts"] = pd.to_numeric(test_df["ts"], errors="coerce")
    test_df["frame_len"] = pd.to_numeric(test_df["frame_len"], errors="coerce").fillna(0).astype(int)
    test_df["direction"] = test_df["direction"].astype(str)
    test_df["is_quic"] = test_df["is_quic"].astype(bool)
    test_df["uid"] = test_df["uid"].astype(str)
    test_df = test_df[["uid", "ts", "frame_len", "direction", "is_quic"]]
    test_df = test_df.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    # Evaluate the surged packet stream through the standard detector path
    eval_full_df = detector.evaluate(test_df, window_seconds=window)
    if not eval_full_df.empty:
        # Align evaluation strictly to the validation windows
        eval_df = eval_full_df.loc[eval_full_df.index.intersection(val_df.index)]
    else:
        eval_df = pd.DataFrame()

    click.echo(f"[4/4] Results")
    click.echo("\n" + "═" * 60 + " Controlled Anomaly Demo Results " + "═" * 60)
    n_eval = len(eval_df)
    n_detected = int(eval_df["is_anomaly"].sum()) if not eval_df.empty else 0

    gt_pos = int(is_anomaly_gt.sum())
    gt_neg = len(is_anomaly_gt) - gt_pos
    # Align ground truth and predictions
    if not eval_df.empty:
        pred_pos = eval_df["is_anomaly"].values
        gt_aligned = is_anomaly_gt.reindex(eval_df.index, fill_value=False).values
        tp = int(np.sum(pred_pos & gt_aligned))
        fp = int(np.sum(pred_pos & ~gt_aligned))
        fn = int(np.sum(~pred_pos & gt_aligned))
        tn = int(np.sum(~pred_pos & ~gt_aligned))
        tpr = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
    else:
        tp = fp = fn = tn = 0
        tpr = fpr = 0.0

    click.echo(f"  Validation windows  : {n_eval}")
    click.echo(f"  Injected anomalies  : {gt_pos} ({100.0 * gt_pos / max(1, n_eval):.1f}% of windows)")
    click.echo(f"  Detected            : {n_detected}")
    click.echo(f"  True Positives      : {tp}")
    click.echo(f"  False Positives     : {fp}")
    click.echo(f"  False Negatives     : {fn}")
    click.echo(f"  Detection Rate (TPR): {tpr:.1%}")
    click.echo(f"  False Positive Rate : {fpr:.1%}")
    click.echo(f"  Threshold τ         : {tau:.4f}")
    click.echo()
    click.echo("  Feature baselines used:")
    for feat, stats in profile.items():
        click.echo(f"    {feat:<35}  median={stats['median']:.2f}  MAD={stats['mad']:.2f}  q99={stats['q99']:.2f}")
    click.echo()
    if not eval_df.empty and n_detected > 0:
        click.echo(f"  Anomalous window details (first 10):")
        click.echo(f"  {'Window ID':<30}  {'Score':>8}  {'GT':>5}  {'Exceeded Features'}")
        click.echo("  " + "-" * 100)
        shown = 0
        for wid, row in eval_df[eval_df["is_anomaly"]].head(10).iterrows():
            gt_label = "ANOM" if is_anomaly_gt.get(wid, False) else "NORM"
            click.echo(f"  {str(wid):<30}  {row['anomaly_score']:>8.3f}  {gt_label:>5}  {row['exceeded_features']}")
            shown += 1
    click.echo("═" * 153)
    click.echo("")
    click.echo("  NOTE: This is a controlled LOCAL demonstration using synthetic traffic surge.")
    click.echo("        These demonstration metrics do NOT represent evidence that a real network attack")
    click.echo("        was detected. Anomaly detection is a statistical indicator — not proof of malice.")

    # Save results
    out_path = Path(paths.get("reports_dir", "reports")) / "baseline_demo_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not eval_df.empty:
        eval_df["ground_truth_anomaly"] = is_anomaly_gt.reindex(eval_df.index, fill_value=False)
        eval_df.to_csv(out_path)
        click.echo(f"\n  Full results saved to: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
@main.command()
@click.argument("bucket_id")
@click.option("--tp", "is_tp", is_flag=True, default=False, help="Mark as True Positive")
@click.option("--fp", "is_fp", is_flag=True, default=False, help="Mark as False Positive")
@click.pass_context
def feedback(ctx: click.Context, bucket_id: str, is_tp: bool, is_fp: bool) -> None:
    """Record analyst TP/FP feedback to update Beta-Binomial posteriors."""
    from models.beta_binomial_fusion import BetaBinomialFusion
    cfg = get_config(ctx.obj["config_path"])
    fusion = BetaBinomialFusion(cfg)

    if is_tp:
        fusion.record_true_positive(bucket_id)
        click.echo(f"✓ TP recorded for bucket '{bucket_id}'")
    elif is_fp:
        fusion.record_false_positive(bucket_id)
        click.echo(f"✓ FP recorded for bucket '{bucket_id}'")
    else:
        click.echo("⚠ Provide --tp or --fp", err=True)
        sys.exit(1)

    posterior = fusion.get_bucket_posterior(bucket_id)
    click.echo(f"  Updated posterior: α={posterior['alpha']:.1f}, β={posterior['beta']:.1f}, "
               f"mean={posterior['posterior_mean']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
@main.command("gen-dict")
@click.pass_context
def gen_dict(ctx: click.Context) -> None:
    """Generate docs/feature_dictionary.md from the feature registry."""
    from features.feature_registry import generate_feature_dictionary_md
    cfg = get_config(ctx.obj["config_path"])
    md = generate_feature_dictionary_md()
    out = Path(cfg["paths"].get("feature_dictionary", "docs/feature_dictionary.md"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    click.echo(f"✓ Feature dictionary written to: {out}")


if __name__ == "__main__":
    main()
