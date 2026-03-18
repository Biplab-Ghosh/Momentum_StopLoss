"""
visualizations.py
=================
Generates all 6 output charts and the summary table for the
Momentum Stop-Loss Strategy backtest.

Charts:
  1. Equity curves (all variants + SPY benchmark)
  2. Drawdown chart
  3. Rolling Sharpe ratio
  4. Monthly returns heatmap (representative variants)
  5. Stop-loss trigger frequency over time
  6. Summary metrics table (saved as CSV + styled PNG)
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.dates as mdates
import seaborn as sns
from typing import Dict, Optional

import config
from performance import equity_curve, max_drawdown, rolling_sharpe

log = logging.getLogger(__name__)

# ── Colour palette ────────────────────────────────────────────────────────
PALETTE_EW  = sns.color_palette("Blues_d",  8)   # blue shades for EW
PALETTE_VW  = sns.color_palette("Oranges_d", 8)  # orange shades for VW
BENCHMARK_COLOR = "black"

STYLE_MAP = {
    "3M":  "-",    # solid
    "6M":  "--",   # dashed
    "9M":  "-.",   # dash-dot
    "12M": ":",    # dotted
}


def _save(fig: plt.Figure, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved → {path}")


def _parse_variant_name(name: str):
    """Parse 'Top15_6M_EW_3M' into (top_n='Top15', lookback='6M', weight='EW', rebal='3M')."""
    parts = name.split("_")
    if len(parts) == 4:
        return parts[0], parts[1], parts[2], parts[3]
    elif len(parts) == 3:
        # Legacy support
        return "Top10", parts[0], parts[1], parts[2]
    return None, None, None, None


# ═══════════════════════════════════════════════════════════════════════════
# 1. Equity Curves
# ═══════════════════════════════════════════════════════════════════════════

def plot_equity_curves(
    all_results: Dict[str, dict],
    save_dir: str = config.RESULTS_DIR,
) -> None:
    """
    Plot equity curves for all variants + SPY benchmark on one chart.
    Lines are grouped and coloured by weighting scheme (EW=blue, VW=orange).
    """
    fig, axes = plt.subplots(1, 2, figsize=(20, 8), sharey=False)
    
    # Use config list for the title
    sizes_str = ", ".join([str(s) for s in config.TOP_N_LIST])
    
    fig.suptitle(
        "Equity Curves — Momentum + Stop-Loss Strategy\n"
        f"(${config.INITIAL_CAPITAL:,.0f} initial capital, {config.STOP_LOSS_LEVEL:.0%} stop-loss, "
        f"Top-{sizes_str} S&P 500 winners)",
        fontsize=13, fontweight="bold"
    )

    for ax_idx, lookback in enumerate(["6M", "12M"]):
        ax = axes[ax_idx]
        ax.set_title(f"{lookback} Momentum Lookback", fontsize=11)

        ew_variants = [n for n in all_results if f"_{lookback}_EW" in n and n != "SPY_Benchmark"]
        vw_variants = [n for n in all_results if f"_{lookback}_VW" in n and n != "SPY_Benchmark"]

        ew_colors = sns.color_palette("Blues",  len(ew_variants) + 2)[2:]
        vw_colors = sns.color_palette("Oranges", len(vw_variants) + 2)[2:]

        for ci, name in enumerate(sorted(ew_variants)):
            tn, lb, ws, rb = _parse_variant_name(name)
            data = all_results[name]
            if "equity_values" in data and not data["equity_values"].empty:
                ax.plot(
                    data["equity_values"].index,
                    data["equity_values"].values,
                    color     = ew_colors[ci % len(ew_colors)],
                    linestyle = STYLE_MAP.get(rb, "-"),
                    linewidth = 1.0,
                    label     = f"{tn}-{rb}",
                    alpha     = 0.7,
                )

        for ci, name in enumerate(sorted(vw_variants)):
            tn, lb, ws, rb = _parse_variant_name(name)
            data = all_results[name]
            if "equity_values" in data and not data["equity_values"].empty:
                ax.plot(
                    data["equity_values"].index,
                    data["equity_values"].values,
                    color     = vw_colors[ci % len(vw_colors)],
                    linestyle = STYLE_MAP.get(rb, "-"),
                    linewidth = 1.0,
                    label     = f"{tn}-{rb}",
                    alpha     = 0.7,
                )

        # Benchmark
        if "SPY_Benchmark" in all_results:
            spy = all_results["SPY_Benchmark"]
            if "equity_values" in spy and not spy["equity_values"].empty:
                ax.plot(
                    spy["equity_values"].index,
                    spy["equity_values"].values,
                    color     = BENCHMARK_COLOR,
                    linestyle = "-",
                    linewidth = 2.2,
                    label     = "SPY B&H",
                    zorder    = 5,
                )

        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("Date")
        ax.set_ylabel("Portfolio Value ($)")
        ax.legend(fontsize=7, ncol=3, loc="upper left")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, os.path.join(save_dir, "equity_curves.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 2. Drawdown Chart
# ═══════════════════════════════════════════════════════════════════════════

def plot_drawdown_chart(
    all_results: Dict[str, dict],
    save_dir: str = config.RESULTS_DIR,
) -> None:
    """Plot rolling drawdown for all variants and benchmark."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 7), sharey=True)
    fig.suptitle("Drawdown — All Strategy Variants vs SPY", fontsize=13, fontweight="bold")

    for ax_idx, lookback in enumerate(["6M", "12M"]):
        ax = axes[ax_idx]
        ax.set_title(f"{lookback} Lookback", fontsize=11)

        for name, data in sorted(all_results.items()):
            if name == "SPY_Benchmark":
                continue
            tn, lb, ws, rb = _parse_variant_name(name)
            if lb != lookback:
                continue
            ret = data.get("returns", pd.Series(dtype=float))
            if ret.empty:
                continue

            eq    = equity_curve(ret)
            peaks = eq.cummax()
            dd    = (eq - peaks) / peaks

            color = PALETTE_EW[2] if ws == "EW" else PALETTE_VW[2]
            ax.plot(
                dd.index, dd.values * 100,
                color=color, linestyle=STYLE_MAP.get(rb, "-"),
                linewidth=0.8, alpha=0.5,
                label=f"{tn}-{ws}-{rb}",
            )

        # Benchmark drawdown
        if "SPY_Benchmark" in all_results:
            spy_ret = all_results["SPY_Benchmark"].get("returns", pd.Series(dtype=float))
            if not spy_ret.empty:
                eq    = equity_curve(spy_ret)
                peaks = eq.cummax()
                dd    = (eq - peaks) / peaks
                ax.plot(dd.index, dd.values * 100,
                        color=BENCHMARK_COLOR, linewidth=2.0, label="SPY B&H", zorder=5)

        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:.0f}%"))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel("Drawdown (%)")
        ax.legend(fontsize=7, ncol=3, loc="lower left")
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="grey", linewidth=0.5)

    plt.tight_layout()
    _save(fig, os.path.join(save_dir, "drawdown_chart.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 3. Rolling Sharpe
# ═══════════════════════════════════════════════════════════════════════════

def plot_rolling_sharpe(
    all_results: Dict[str, dict],
    rf_returns: Optional[pd.Series] = None,
    window: int = config.ROLLING_WINDOW,
    save_dir: str = config.RESULTS_DIR,
) -> None:
    """12-month rolling Sharpe ratio for all variants and benchmark."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 7), sharey=True)
    fig.suptitle(
        f"Rolling {window}-Month Sharpe Ratio — All Variants vs SPY",
        fontsize=13, fontweight="bold"
    )

    for ax_idx, lookback in enumerate(["6M", "12M"]):
        ax = axes[ax_idx]
        ax.set_title(f"{lookback} Lookback", fontsize=11)

        for name, data in sorted(all_results.items()):
            if name == "SPY_Benchmark":
                continue
            tn, lb, ws, rb = _parse_variant_name(name)
            if lb != lookback:
                continue
            ret = data.get("returns", pd.Series(dtype=float))
            if len(ret) < window:
                continue
            rf = rf_returns.reindex(ret.index) if rf_returns is not None else None
            rs = rolling_sharpe(ret, window, rf)

            color = PALETTE_EW[2] if ws == "EW" else PALETTE_VW[2]
            ax.plot(rs.index, rs.values,
                    color=color, linestyle=STYLE_MAP.get(rb, "-"),
                    linewidth=0.8, alpha=0.6, label=f"{tn}-{ws}-{rb}")

        # Benchmark
        if "SPY_Benchmark" in all_results:
            spy_ret = all_results["SPY_Benchmark"].get("returns", pd.Series(dtype=float))
            if len(spy_ret) >= window:
                rs_spy = rolling_sharpe(spy_ret, window, rf_returns)
                ax.plot(rs_spy.index, rs_spy.values,
                        color=BENCHMARK_COLOR, linewidth=2.0, label="SPY B&H", zorder=5)

        ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel("Rolling Sharpe Ratio")
        ax.legend(fontsize=7, ncol=3)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, os.path.join(save_dir, "rolling_sharpe.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 4. Monthly Returns Heatmaps
# ═══════════════════════════════════════════════════════════════════════════

def plot_monthly_heatmaps(
    all_results: Dict[str, dict],
    save_dir: str = config.RESULTS_DIR,
    representative_only: bool = True,
) -> None:
    """
    Calendar heatmap of monthly returns.
    If representative_only=True, plots 4 representative variants (one per rebal freq)
    for the Top50_6M_EW lookback only.
    """
    if representative_only:
        # Default to showing the top performing configuration (often Top50)
        variants_to_plot = [
            n for n in all_results
            if "Top50_6M_EW" in n and n != "SPY_Benchmark"
        ]
        if not variants_to_plot:
             variants_to_plot = [n for n in list(all_results.keys())[:4] if n != "SPY_Benchmark"]
    else:
        variants_to_plot = [n for n in all_results if n != "SPY_Benchmark"]

    for name in variants_to_plot:
        data = all_results[name]
        ret  = data.get("returns", pd.Series(dtype=float))
        if ret.empty:
            continue

        _plot_single_heatmap(ret, name, save_dir)

    # Always plot SPY heatmap
    if "SPY_Benchmark" in all_results:
        spy_ret = all_results["SPY_Benchmark"].get("returns", pd.Series(dtype=float))
        if not spy_ret.empty:
            _plot_single_heatmap(spy_ret, "SPY_Benchmark", save_dir)


def _plot_single_heatmap(
    returns: pd.Series,
    name: str,
    save_dir: str,
) -> None:
    """Generate one calendar heatmap for a return series."""
    ret = returns.copy()
    ret.index = pd.to_datetime(ret.index)

    # Build year × month matrix
    monthly = ret * 100   # convert to percentage
    pivot   = monthly.groupby([monthly.index.year, monthly.index.month]).mean()

    if pivot.empty:
        return

    try:
        pivot_table = pivot.unstack(level=-1)
    except Exception:
        return

    pivot_table.columns = [
        pd.Timestamp(2000, m, 1).strftime("%b")
        for m in pivot_table.columns
    ]

    fig, ax = plt.subplots(figsize=(14, max(4, len(pivot_table) * 0.5)))
    sns.heatmap(
        pivot_table,
        annot      = True,
        fmt        = ".1f",
        center     = 0,
        cmap       = "RdYlGn",
        linewidths = 0.5,
        ax         = ax,
        cbar_kws   = {"label": "Return (%)"},
    )
    ax.set_title(f"Monthly Returns Heatmap — {name}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Year")

    _save(fig, os.path.join(save_dir, f"heatmap_{name}.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 5. Stop-Loss Trigger Frequency
# ═══════════════════════════════════════════════════════════════════════════

def plot_stoploss_frequency(
    all_results: Dict[str, dict],
    benchmark_data: Optional[pd.Series] = None,
    save_dir: str = config.RESULTS_DIR,
) -> None:
    """
    Bar chart of stop-loss trigger % per period (averaged across variants
    with same lookback), overlaid with market volatility proxy (SPY monthly vol).
    """
    # Compute average trigger rate across all variants
    trig_series_list = []
    for name, data in all_results.items():
        if "trigger_rates" in data and not data["trigger_rates"].empty:
            trig_series_list.append(data["trigger_rates"])

    if not trig_series_list:
        log.warning("No trigger rate data to plot.")
        return

    # Average across variants
    trig_df  = pd.concat(trig_series_list, axis=1)
    avg_trig = trig_df.mean(axis=1) * 100    # convert to %

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    fig.suptitle(
        "Stop-Loss Trigger Frequency over Time",
        fontsize=13, fontweight="bold"
    )

    # Top panel: trigger rate bars
    ax1.bar(avg_trig.index, avg_trig.values, color="steelblue", alpha=0.7, width=20)
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax1.set_ylabel("Avg % Positions Triggered")
    ax1.set_title("Average Stop-Loss Trigger Rate (across all variants)")
    ax1.grid(True, axis="y", alpha=0.3)

    # Bottom panel: SPY monthly returns (proxy for market stress)
    if "SPY_Benchmark" in all_results:
        spy_ret = all_results["SPY_Benchmark"].get("returns", pd.Series(dtype=float))
        if not spy_ret.empty:
            # Rolling 3-month realised volatility
            spy_vol = spy_ret.rolling(3).std() * np.sqrt(12) * 100
            ax2.fill_between(spy_vol.index, 0, spy_vol.values,
                             alpha=0.5, color="tomato", label="SPY 3M Rolling Vol")
            ax2.set_ylabel("SPY 3M Realised Vol (%)")
            ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:.0f}%"))
            ax2.legend(fontsize=9)
            ax2.grid(True, axis="y", alpha=0.3)
            ax2.set_title("Market Stress Indicator (SPY Rolling Volatility)")

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_major_locator(mdates.YearLocator(3))
    ax2.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    _save(fig, os.path.join(save_dir, "stoploss_frequency.png"))


# ═══════════════════════════════════════════════════════════════════════════
# 6. Summary Table
# ═══════════════════════════════════════════════════════════════════════════

def save_summary_table(
    metrics_df: pd.DataFrame,
    save_dir: str = config.RESULTS_DIR,
) -> None:
    """Save the summary metrics DataFrame to CSV."""
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "results_summary.csv")
    metrics_df.to_csv(csv_path)
    log.info(f"  Summary table saved → {csv_path}")

    # Also print a formatted version to console
    print("\n" + "=" * 80)
    print("STRATEGY COMPARISON — SUMMARY METRICS")
    print("=" * 80)
    try:
        with pd.option_context(
            "display.max_columns", None,
            "display.width", 160,
            "display.float_format", "{:.2f}".format,
        ):
            print(metrics_df.to_string())
    except Exception:
        print(metrics_df)
    print("=" * 80)


# ═══════════════════════════════════════════════════════════════════════════
# Master plot function
# ═══════════════════════════════════════════════════════════════════════════

def generate_all_charts(
    all_results: Dict[str, dict],
    metrics_df: pd.DataFrame,
    rf_returns: Optional[pd.Series] = None,
    save_dir: str = config.RESULTS_DIR,
) -> None:
    """Run all 6 visualisation functions."""
    os.makedirs(save_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 9})

    log.info("Generating charts …")
    log.info("  1/6 Equity curves …")
    plot_equity_curves(all_results, save_dir)

    log.info("  2/6 Drawdown chart …")
    plot_drawdown_chart(all_results, save_dir)

    log.info("  3/6 Rolling Sharpe …")
    plot_rolling_sharpe(all_results, rf_returns, save_dir=save_dir)

    log.info("  4/6 Monthly heatmaps …")
    plot_monthly_heatmaps(all_results, save_dir)

    log.info("  5/6 Stop-loss frequency …")
    plot_stoploss_frequency(all_results, save_dir=save_dir)

    log.info("  6/6 Summary table …")
    save_summary_table(metrics_df, save_dir)

    log.info(f"All charts saved to ./{save_dir}/")
