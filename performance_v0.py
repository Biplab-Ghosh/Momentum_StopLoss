"""
performance.py
==============
Computes all performance metrics from a monthly return series.
All metrics use (A) geometric (compound) returns — no arithmetic averaging
unless specifically required (e.g., CAPM beta as a by-product).

Metrics:
  • Total Return     (compound)
  • CAGR             (annualised compound growth)
  • Sharpe Ratio     (annualised, excess over T-bill)
  • Sortino Ratio    (downside deviation, 0% target)
  • Max Drawdown
  • Win Rate         (% periods positive)
  • Worst Period Loss
  • Annualised Volatility
  • Alpha vs Benchmark (CAGR difference)
  • Stop-Loss Trigger Rate
"""

import numpy as np
import pandas as pd
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════
# Core geometric helpers
# ═══════════════════════════════════════════════════════════════════════════

def geometric_mean_return(returns: pd.Series) -> float:
    """
    (A) Geometric mean return per period.
    = (∏(1 + r_i))^(1/n) - 1
    """
    if returns.empty:
        return np.nan
    clean = returns.dropna()
    if len(clean) == 0:
        return np.nan
    return float(np.prod(1 + clean) ** (1 / len(clean)) - 1)


def cagr(returns: pd.Series, periods_per_year: float = 12) -> float:
    """
    Annualised compound growth rate from a periodic return series.
    (A) CAGR = (∏(1 + r_i))^(periods_per_year / n) - 1
    """
    clean = returns.dropna()
    if len(clean) == 0:
        return np.nan
    total_return = float(np.prod(1 + clean))
    n = len(clean)
    return float(total_return ** (periods_per_year / n) - 1)


def total_return(returns: pd.Series) -> float:
    """
    (A) Total compound return over the full series.
    = ∏(1 + r_i) - 1
    """
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    return float(np.prod(1 + clean) - 1)


def equity_curve(returns: pd.Series, initial_value: float = 1.0) -> pd.Series:
    """
    Build cumulative equity curve from a periodic return series.
    equity[t] = initial × ∏_{i=0}^{t}(1 + r_i)
    """
    return initial_value * (1 + returns.dropna()).cumprod()


def annualised_volatility(returns: pd.Series, periods_per_year: float = 12) -> float:
    """
    Annualised standard deviation of returns.
    Note: uses sample std of raw returns (not log returns) for consistency
    with portfolio literature convention.
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan
    return float(clean.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    rf_returns: Optional[pd.Series] = None,
    periods_per_year: float = 12,
) -> float:
    """
    Annualised Sharpe ratio.
    Sharpe = (mean excess return / std) × √(periods_per_year)
    where excess return = strategy return - risk-free rate per period.

    Note: we use ARITHMETIC mean of excess returns for Sharpe (standard
    convention in portfolio literature), but the returns series itself
    is based on geometric compounding.
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan

    if rf_returns is not None:
        rf = rf_returns.reindex(clean.index).fillna(0.0)
        excess = clean - rf
    else:
        excess = clean

    mean_excess = excess.mean()
    std_excess  = excess.std(ddof=1)

    if std_excess == 0 or np.isnan(std_excess):
        return np.nan

    return float((mean_excess / std_excess) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    rf_returns: Optional[pd.Series] = None,
    target: float = 0.0,
    periods_per_year: float = 12,
) -> float:
    """
    Annualised Sortino ratio.
    Sortino = (mean excess return / downside deviation) × √(periods_per_year)
    Downside deviation uses only returns below `target` (default 0%).
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan

    if rf_returns is not None:
        rf = rf_returns.reindex(clean.index).fillna(0.0)
        excess = clean - rf
    else:
        excess = clean

    mean_excess    = excess.mean()
    downside       = excess[excess < target]
    if len(downside) == 0:
        return np.inf   # No downside periods

    downside_dev = np.sqrt(np.mean(downside ** 2))
    if downside_dev == 0:
        return np.nan

    return float((mean_excess / downside_dev) * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """
    Maximum peak-to-trough drawdown from the equity curve.
    Returns a negative value (e.g., -0.35 for 35% drawdown).
    """
    if returns.empty:
        return np.nan
    curve  = equity_curve(returns.dropna())
    peaks  = curve.cummax()
    dd     = (curve - peaks) / peaks
    return float(dd.min())


def win_rate(returns: pd.Series) -> float:
    """Fraction of periods with positive return."""
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    return float((clean > 0).mean())


def rolling_sharpe(
    returns: pd.Series,
    window: int = 12,
    rf_returns: Optional[pd.Series] = None,
    periods_per_year: float = 12,
) -> pd.Series:
    """
    Rolling Sharpe ratio with a fixed window.
    """
    result = {}
    for i in range(window, len(returns) + 1):
        window_ret = returns.iloc[i - window: i]
        rf_window  = rf_returns.iloc[i - window: i] if rf_returns is not None else None
        result[returns.index[i - 1]] = sharpe_ratio(
            window_ret, rf_window, periods_per_year
        )
    return pd.Series(result)


# ═══════════════════════════════════════════════════════════════════════════
# Aggregate metrics into a single summary dict
# ═══════════════════════════════════════════════════════════════════════════

def compute_all_metrics(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    rf_returns: Optional[pd.Series] = None,
    periods_per_year: float = 12,
    stoploss_trigger_rates: Optional[pd.Series] = None,
    initial_capital: float = 100_000.0,
) -> dict:
    """
    Compute all performance metrics for a strategy return series.

    Parameters
    ----------
    strategy_returns       : pd.Series of periodic (monthly) portfolio returns
    benchmark_returns      : pd.Series of periodic benchmark (SPY) returns
    rf_returns             : pd.Series of periodic risk-free returns
    periods_per_year       : 12 for monthly
    stoploss_trigger_rates : pd.Series of % positions triggered per period
    initial_capital        : starting capital in dollars

    Returns
    -------
    dict of metric_name → value
    """
    strat  = strategy_returns.dropna()
    bench  = benchmark_returns.reindex(strat.index).dropna()
    rf_ser = rf_returns.reindex(strat.index).fillna(0) if rf_returns is not None else None

    strat_cagr = cagr(strat, periods_per_year)
    bench_cagr = cagr(bench, periods_per_year) if not bench.empty else np.nan

    final_value = initial_capital * (1.0 + total_return(strat))

    m = {
        "Total Return (%)":         round(total_return(strat) * 100, 2),
        "Final Portfolio Value ($)": round(final_value, 2),
        "CAGR (%)":                  round(strat_cagr * 100, 2) if not np.isnan(strat_cagr) else np.nan,
        "Benchmark CAGR (%)":        round(bench_cagr * 100, 2) if not np.isnan(bench_cagr) else np.nan,
        "Alpha vs Benchmark (%)":    round(
            (strat_cagr - bench_cagr) * 100, 2
        ) if not (np.isnan(strat_cagr) or np.isnan(bench_cagr)) else np.nan,
        "Sharpe Ratio":              round(sharpe_ratio(strat, rf_ser, periods_per_year), 3),
        "Sortino Ratio":             round(sortino_ratio(strat, rf_ser, periods_per_year=periods_per_year), 3),
        "Annualised Volatility (%)": round(annualised_volatility(strat, periods_per_year) * 100, 2),
        "Max Drawdown (%)":          round(max_drawdown(strat) * 100, 2),
        "Win Rate (%)":              round(win_rate(strat) * 100, 2),
        "Worst Period Loss (%)":     round(float(strat.min()) * 100, 2),
        "Best Period Return (%)":    round(float(strat.max()) * 100, 2),
        "Num Periods":               len(strat),
    }

    if stoploss_trigger_rates is not None and not stoploss_trigger_rates.empty:
        aligned = stoploss_trigger_rates.reindex(strat.index)
        m["Avg Stop-Loss Trigger Rate (%)"] = round(float(aligned.mean()) * 100, 2)

    return m


def build_metrics_table(
    all_results: dict,
    benchmark_returns: pd.Series,
    rf_returns: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Build a summary DataFrame comparing all 16 strategy variants.

    Parameters
    ----------
    all_results : dict mapping variant_name → dict with keys:
                  "returns"         : pd.Series of periodic returns
                  "trigger_rates"   : pd.Series of trigger rates (optional)
    benchmark_returns : pd.Series of SPY returns
    rf_returns        : pd.Series of risk-free rates

    Returns
    -------
    pd.DataFrame  indexed by variant name, columns = metrics
    """
    rows = {}
    for variant_name, data in all_results.items():
        strat_ret = data.get("returns", pd.Series(dtype=float))
        trig_rate = data.get("trigger_rates", None)

        m = compute_all_metrics(
            strategy_returns       = strat_ret,
            benchmark_returns      = benchmark_returns,
            rf_returns             = rf_returns,
            stoploss_trigger_rates = trig_rate,
        )
        rows[variant_name] = m

    # Also add benchmark row
    bench_metrics = compute_all_metrics(
        strategy_returns       = benchmark_returns,
        benchmark_returns      = benchmark_returns,
        rf_returns             = rf_returns,
    )
    rows["SPY_Benchmark"] = bench_metrics

    return pd.DataFrame(rows).T
