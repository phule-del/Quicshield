"""
QuicShield Experimental Evaluation Runner — scripts/run_evaluation.py

Standalone script to execute the full QuicShield evaluation pipeline:
  1. Generates (or reloads) a reproducible synthetic labeled dataset.
  2. Trains four model variants (A, B, C, D) via ablation study.
  3. Runs Tier-2 BGMM + Beta-Binomial fusion for Model D.
  4. Computes comprehensive metrics (F1, ROC-AUC, PR-AUC, MCC, ECE, latency…).
  5. Generates 12 publication-quality (300 DPI) PNG figures.
  6. Writes CSV metric tables and a Markdown evaluation report.

Usage (from project root in conda env):
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --n-samples 3000
    python scripts/run_evaluation.py --force-retrain
    python scripts/run_evaluation.py --config config/config.yaml --n-samples 5000

All output is written to:
    reports/figures/   — 12 PNG figures (300 DPI)
    reports/tables/    — evaluation_metrics_full.csv, threshold_sensitivity.csv
    reports/           — evaluation_report.md
    data/processed/    — synthetic_eval_data.npz (cached dataset)

Requirements:
    conda activate quicshield   (or: pip install -r requirements.txt)
    All packages in requirements.txt must be installed.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# ── Add src to Python path ───────────────────────────────────────────────────
# This enables `from evaluation.xxx import ...` and `from models.xxx import ...`
# when running from the project root or from inside scripts/.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QuicShield — Experimental Evaluation Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (default: auto-detected from repo root)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5000,
        help="Number of synthetic QUIC flow samples to generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides config.yaml random_seed if set)",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        default=False,
        help="Re-train all models even if cached artifacts exist",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_logging(args.log_level)
    logger = logging.getLogger("run_evaluation")

    logger.info("QuicShield Evaluation Runner — starting")
    logger.info("Repo root: %s", _REPO_ROOT)
    logger.info("Source dir: %s", _SRC_DIR)

    # ── Load config ───────────────────────────────────────────────────────────
    # Change working directory to repo root so relative paths in config.yaml
    # (e.g. data/processed/models) resolve correctly.
    import os
    os.chdir(_REPO_ROOT)
    logger.info("Working directory set to: %s", _REPO_ROOT)

    from config_loader import get_config, setup_logging
    cfg = get_config(args.config)
    setup_logging(args.config)

    logger.info("Config loaded. random_seed=%d", cfg.get("random_seed", 42))

    # ── Run evaluation ────────────────────────────────────────────────────────
    from evaluation.orchestrator import EvaluationOrchestrator

    orch = EvaluationOrchestrator(
        config=cfg,
        n_samples=args.n_samples,
        random_seed=args.seed,
        force_retrain=args.force_retrain,
    )

    results = orch.run()

    # ── Print summary ─────────────────────────────────────────────────────────
    metrics_df = results.get("metrics_df")
    if metrics_df is not None and not metrics_df.empty:
        logger.info("\n%s", "=" * 70)
        logger.info("ABLATION STUDY SUMMARY")
        logger.info("%s", "=" * 70)
        cols = ["variant", "f1_macro", "roc_auc_macro", "mcc", "latency_ms_per_conn"]
        available = [c for c in cols if c in metrics_df.columns]
        print("\n" + metrics_df[available].to_string(index=False) + "\n")

    full_csv = _REPO_ROOT / "reports" / "tables" / "evaluation_metrics_full.csv"
    report_md = _REPO_ROOT / "reports" / "evaluation_report.md"

    logger.info("All outputs written.")
    logger.info("  Full metrics CSV : %s", full_csv)
    logger.info("  Evaluation report: %s", report_md)
    logger.info("  Figures directory: %s", _REPO_ROOT / "reports" / "figures")


if __name__ == "__main__":
    main()
