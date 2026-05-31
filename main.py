"""
main.py
=======
Entry point for the Momentum + Stop-Loss Strategy backtest.
Runs the complete pipeline:
  1. Load data (historical S&P 500 constituents, prices, T-bill, benchmark)
  2. Run all 48 strategy variants
  3. Compute performance metrics
  4. Generate all charts and summary table

Usage:
  python main.py

  Optional flags (edit config.py or pass overrides):
    --start  YYYY-MM-DD   (default: config.START_DATE)
    --end    YYYY-MM-DD   (default: today)
    --nocache             (force re-download, ignore cached data)
"""

import argparse
import logging
import os
import sys
import pandas as pd

import config
from data_loader import DataLoader
from backtester import MasterBacktester
from performance import build_metrics_table
from visualizations import generate_all_charts

# ── Logging setup ─────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
    handlers= [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(config.RESULTS_DIR, "backtest.log"), mode="w")
            if os.path.exists(config.RESULTS_DIR)
            else logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Momentum Stop-Loss Backtest")
    p.add_argument("--start",   type=str, default=config.START_DATE,
                   help="Backtest start date YYYY-MM-DD")
    p.add_argument("--end",     type=str, default=None,
                   help="Backtest end date YYYY-MM-DD (default: today)")
    p.add_argument("--nocache", action="store_true",
                   help="Force re-download (ignore cached data)")
    p.add_argument("--logdebug", action="store_true",
                   help="Enable DEBUG level logging")
    return p.parse_args()


def clear_cache(cache_dir: str = config.CACHE_DIR) -> None:
    """Remove all cached data files to force re-download."""
    import glob
    files = glob.glob(os.path.join(cache_dir, "*.parquet")) + \
            glob.glob(os.path.join(cache_dir, "*.csv"))
    for f in files:
        os.remove(f)
        log.info(f"Removed cache: {f}")


# ═══════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.CACHE_DIR,   exist_ok=True)

    args = parse_args()

    if args.logdebug:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.nocache:
        clear_cache()

    start_date = pd.Timestamp(args.start)
    end_date   = pd.Timestamp(args.end) if args.end else pd.Timestamp.today()

    log.info("=" * 65)
    log.info("  MOMENTUM + STOP-LOSS STRATEGY BACKTEST")
    log.info(f"  Based on Han, Zhou & Zhu (2014)")
    log.info("=" * 65)
    log.info(f"  Universe       : S&P 500 (historical constituents)")
    log.info(f"  Top N stocks   : {config.TOP_N_LIST}")
    log.info(f"  Stop-loss level: {config.STOP_LOSS_LEVEL:.0%}")
    log.info(f"  Min price      : ${config.MIN_STOCK_PRICE}")
    log.info(f"  Trans. cost    : {config.TRANSACTION_COST:.2%} per trade")
    log.info(f"  Initial capital: ${config.INITIAL_CAPITAL:,.0f}")
    log.info(f"  Period         : {start_date.date()} → {end_date.date()}")
    log.info(f"  Variants       : 48 (3 sizes × 2 lookbacks × 2 weights × 4 rebals)")
    log.info("=" * 65)

    # ── Step 1: Load Data ──────────────────────────────────────────────────
    log.info("\n[1/4] Loading data …")
    dl = DataLoader(
        start_date = str(start_date.date()),
        end_date   = str(end_date.date()),
        allow_survivorship_bias=True
    )
    dl.load_all()

    # Print data summary
    summary = dl.summary()
    log.info("\nData Summary:")
    for k, v in summary.items():
        log.info(f"  {k:40s}: {v}")

    if summary.get("survivorship_bias_flag"):
        log.warning(
            "\n⚠ SURVIVORSHIP BIAS WARNING: Using current S&P 500 list. "
            "Results are likely upward-biased. See data_loader.py for details.\n"
        )

    # ── Step 2: Run All 48 Variants ────────────────────────────────────────
    log.info("\n[2/4] Running all 48 strategy variants …")
    master = MasterBacktester(dl)
    all_results = master.run_all(
        start_date = start_date,
        end_date   = end_date,
        save_dir   = config.RESULTS_DIR,
    )

    # ── Step 3: Compute Performance Metrics ───────────────────────────────
    log.info("\n[3/4] Computing performance metrics …")

    # Build monthly risk-free rate series aligned to strategy return dates
    spy_monthly = dl.benchmark.resample("BME").last().pct_change().dropna()
    tbill_monthly = dl.tbill_daily.resample("BME").apply(
        lambda x: float((1 + x).prod() - 1) if len(x) > 0 else 0.0
    )

    metrics_df = build_metrics_table(
        all_results       = {k: v for k, v in all_results.items() if k != "SPY_Benchmark"},
        benchmark_returns = spy_monthly,
        rf_returns        = tbill_monthly,
    )

    # Save metrics to CSV
    csv_path = os.path.join(config.RESULTS_DIR, "results_summary.csv")
    metrics_df.to_csv(csv_path)
    log.info(f"  Metrics saved → {csv_path}")

    # Print top-5 variants by Sharpe ratio
    if "Sharpe Ratio" in metrics_df.columns:
        top5 = metrics_df["Sharpe Ratio"].dropna().sort_values(ascending=False).head(5)
        log.info("\n  Top-5 variants by Sharpe Ratio:")
        for name, sr in top5.items():
            cagr_val = metrics_df.loc[name, "CAGR (%)"] if "CAGR (%)" in metrics_df.columns else "N/A"
            mdd_val  = metrics_df.loc[name, "Max Drawdown (%)"] if "Max Drawdown (%)" in metrics_df.columns else "N/A"
            log.info(f"    {name:25s}  Sharpe={sr:.3f}  CAGR={cagr_val}%  MDD={mdd_val}%")

    # ── Step 4: Generate Charts ───────────────────────────────────────────
    log.info("\n[4/4] Generating charts …")
    generate_all_charts(
        all_results = all_results,
        metrics_df  = metrics_df,
        rf_returns  = tbill_monthly,
        save_dir    = config.RESULTS_DIR,
    )

    # ── Final Summary ─────────────────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("  BACKTEST COMPLETE")
    log.info(f"  Output files saved to: ./{config.RESULTS_DIR}/")
    log.info("=" * 65)

    print("\n📁 Output Files:")
    output_files = [
        ("results_summary.csv",     "Full metrics table (48 variants + benchmark)"),
        ("equity_curves.png",       "Equity curves for all 48 variants + SPY"),
        ("drawdown_chart.png",      "Rolling drawdown comparison"),
        ("rolling_sharpe.png",      "12-month rolling Sharpe ratio"),
        ("heatmap_*.png",           "Monthly returns calendar heatmaps"),
        ("stoploss_frequency.png",  "Stop-loss trigger frequency over time"),
        ("backtest.log",            "Full execution log"),
        ("returns_*.csv",           "Per-variant return series CSVs"),
    ]
    for fname, desc in output_files:
        print(f"  {fname:35s}  {desc}")


if __name__ == "__main__":
    main()
