"""
performance.py  (FIXED)
=======================
Computes all performance metrics from a periodic return series.

FIX #1 — CAGR periods_per_year:
    Every metric function now accepts `rebal_months` (default=1 for monthly).
    periods_per_year is computed as 12 / rebal_months.
    Previously hardcoded to 12, which inflated CAGR by up to 451 ppts for
    quarterly/annual strategies while SPY (monthly) was accidentally correct.

FIX #2 — Volatility and Sharpe annualisation:
    Same root cause as #1.  annualised_volatility × sqrt(12) and
    sharpe × sqrt(12) were both wrong for non-monthly series.
    Overstatement factor was sqrt(rebal_months):
        3M → 1.73×  |  6M → 2.45×  |  9M → 3.00×  |  12M → 3.46×

The cleanest pattern is: convert every strategy's periodic returns to
their monthly-equivalent returns ONCE, then always use periods_per_year=12.
Both approaches are supported:
  A) Pass rebal_months= to each function (explicit, no conversion needed).
  B) Call to_monthly_returns() first, then use default rebal_months=1.

All other metric logic (geometric compounding, Sortino, drawdown, etc.)
is unchanged and was already correct.
"""

import numpy as np
import pandas as pd
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _ppy(rebal_months: int) -> float:
    """
    Convert rebalancing frequency in months to periods-per-year.
    Examples:  1 → 12.0   |  3 → 4.0   |  6 → 2.0   |  12 → 1.0
    """
    if rebal_months < 1:
        raise ValueError(f"rebal_months must be >= 1, got {rebal_months}")
    return 12.0 / rebal_months


def to_monthly_returns(period_returns: pd.Series, rebal_months: int) -> pd.Series:
    """
    Convert periodic compound returns to their monthly-equivalent.

    Each period return R covers rebal_months months, so the per-month
    geometric equivalent is (1+R)^(1/rebal_months) - 1.

    This lets you feed the result into any metric function with the
    default rebal_months=1, eliminating all frequency-confusion.
    """
    if rebal_months == 1:
        return period_returns.copy()
    return (1 + period_returns.dropna()) ** (1.0 / rebal_months) - 1


# ═══════════════════════════════════════════════════════════════════════════
# Core geometric helpers
# ═══════════════════════════════════════════════════════════════════════════

def geometric_mean_return(returns: pd.Series, rebal_months: int = 1) -> float:
    """
    (A) Geometric mean return per period.
    = (∏(1 + r_i))^(1/n) - 1

    rebal_months is accepted for signature consistency but does not change
    the per-period geometric mean — only annualisation functions need it.
    """
    clean = returns.dropna()
    if len(clean) == 0:
        return np.nan
    return float(np.prod(1 + clean) ** (1.0 / len(clean)) - 1)


def total_return(returns: pd.Series) -> float:
    """
    (A) Total compound return over the full series.
    = ∏(1 + r_i) - 1
    Independent of rebal_months — total return is total return.
    """
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    return float(np.prod(1 + clean) - 1)


def cagr(returns: pd.Series, rebal_months: int = 1) -> float:
    """
    Annualised compound growth rate from a periodic return series.

    FIX: periods_per_year = 12 / rebal_months  (was always 12).

    Formula: CAGR = (∏(1+r_i))^(PPY/n) - 1
    where PPY = 12 / rebal_months and n = number of observed periods.

    Examples of the fix:
        12M rebal, 33 periods: PPY=1  →  CAGR ≈ 15%  (was 467% with PPY=12)
         6M rebal, 65 periods: PPY=2  →  CAGR ≈ 12%  (was 100% with PPY=12)
         3M rebal,128 periods: PPY=4  →  CAGR ≈ 15%  (was 51%  with PPY=12)
        Monthly (SPY), 398:    PPY=12 →  CAGR ≈ 10.5% (unchanged — was correct)
    """
    clean = returns.dropna()
    if len(clean) == 0:
        return np.nan
    periods_per_year = _ppy(rebal_months)
    total            = float(np.prod(1 + clean))
    n                = len(clean)
    return float(total ** (periods_per_year / n) - 1)


def equity_curve(returns: pd.Series, initial_value: float = 1.0) -> pd.Series:
    """
    Build cumulative equity curve from a periodic return series.
    equity[t] = initial × ∏_{i=0}^{t}(1 + r_i)
    Not affected by rebal_months — uses raw period returns.
    """
    clean = returns.dropna()
    if clean.empty:
        return pd.Series(dtype=float)
    return initial_value * (1 + clean).cumprod()


def annualised_volatility(returns: pd.Series, rebal_months: int = 1) -> float:
    """
    Annualised standard deviation of returns.

    FIX: annualisation factor = sqrt(12 / rebal_months)  (was always sqrt(12)).

    The period standard deviation is scaled up to annual by sqrt(PPY).
    Overstatement under the old code was sqrt(rebal_months):
        3M: 1.73×  |  6M: 2.45×  |  9M: 3.00×  |  12M: 3.46×
    SPY (1M) was accidentally correct.
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan
    periods_per_year = _ppy(rebal_months)
    return float(clean.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    rf_returns: Optional[pd.Series] = None,
    rebal_months: int = 1,
) -> float:
    """
    Annualised Sharpe ratio.

    FIX: annualisation factor = sqrt(12 / rebal_months)  (was always sqrt(12)).

    Sharpe = (mean_excess / std_excess) × sqrt(PPY)
    where PPY = 12 / rebal_months.

    Corrected values for 12M-rebalancing variants (factor was 3.46×):
        6M_EW_12M:  1.665 → 0.48   (literature: 0.369 Han et al.)
        12M_EW_12M: 1.794 → 0.52
        12M_VW_12M: 1.866 → 0.54
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan

    if rf_returns is not None:
        rf     = rf_returns.reindex(clean.index).fillna(0.0)
        excess = clean - rf
    else:
        excess = clean

    mean_excess = float(excess.mean())
    std_excess  = float(excess.std(ddof=1))

    if std_excess == 0 or np.isnan(std_excess):
        return np.nan

    periods_per_year = _ppy(rebal_months)
    return float((mean_excess / std_excess) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    rf_returns: Optional[pd.Series] = None,
    target: float = 0.0,
    rebal_months: int = 1,
) -> float:
    """
    Annualised Sortino ratio.

    FIX: annualisation factor = sqrt(12 / rebal_months)  (was always sqrt(12)).

    Sortino = (mean_excess / downside_deviation) × sqrt(PPY)
    Downside deviation uses only returns below `target` (default 0%).
    """
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan

    if rf_returns is not None:
        rf     = rf_returns.reindex(clean.index).fillna(0.0)
        excess = clean - rf
    else:
        excess = clean

    mean_excess = float(excess.mean())
    downside    = excess[excess < target]
    if len(downside) == 0:
        return np.inf

    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    if downside_dev == 0:
        return np.nan

    periods_per_year = _ppy(rebal_months)
    return float((mean_excess / downside_dev) * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """
    Maximum peak-to-trough drawdown from the equity curve.
    Returns a negative value (e.g., -0.35 for a 35% drawdown).
    Not affected by rebal_months.
    """
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    curve  = equity_curve(clean)
    peaks  = curve.cummax()
    dd     = (curve - peaks) / peaks
    return float(dd.min())


def win_rate(returns: pd.Series) -> float:
    """Fraction of periods with positive return. Not affected by rebal_months."""
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    return float((clean > 0).mean())


def rolling_sharpe(
    returns: pd.Series,
    window: int = 12,
    rf_returns: Optional[pd.Series] = None,
    rebal_months: int = 1,
) -> pd.Series:
    """
    Rolling Sharpe ratio with a fixed window.
    FIX: passes rebal_months through to sharpe_ratio().
    Window is expressed in number of periods (not months).
    """
    result = {}
    idx    = returns.index
    for i in range(window, len(returns) + 1):
        window_ret = returns.iloc[i - window: i]
        rf_window  = rf_returns.iloc[i - window: i] if rf_returns is not None else None
        result[idx[i - 1]] = sharpe_ratio(window_ret, rf_window, rebal_months)
    return pd.Series(result)


# ═══════════════════════════════════════════════════════════════════════════
# Aggregate metrics into a single summary dict
# ═══════════════════════════════════════════════════════════════════════════

def compute_all_metrics(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    rf_returns: Optional[pd.Series] = None,
    rebal_months: int = 1,
    stoploss_trigger_rates: Optional[pd.Series] = None,
    initial_capital: float = 100_000.0,
) -> dict:
    """
    Compute all performance metrics for a strategy return series.

    Parameters
    ----------
    strategy_returns       : periodic (e.g. quarterly, semi-annual) portfolio returns
    benchmark_returns      : periodic benchmark (SPY) returns, monthly recommended
    rf_returns             : periodic risk-free rate returns (same frequency as strategy)
    rebal_months           : FIX — rebalancing interval in months (1, 3, 6, 9, or 12)
                             Used to compute periods_per_year for annualisation.
    stoploss_trigger_rates : fraction of positions triggered per period
    initial_capital        : starting capital in dollars

    Returns
    -------
    dict of metric_name → value
    """
    strat  = strategy_returns.dropna()
    bench  = benchmark_returns.dropna()
    rf_ser = rf_returns.reindex(strat.index).fillna(0) if rf_returns is not None else None

    # Benchmark: always compute its CAGR as monthly (it's SPY monthly)
    bench_cagr = cagr(bench, rebal_months=1) if not bench.empty else np.nan

    strat_cagr = cagr(strat, rebal_months=rebal_months)
    final_val  = initial_capital * (1.0 + total_return(strat))

    m = {
        "Total Return (%)":         round(total_return(strat) * 100,              2),
        "Final Portfolio Value ($)": round(final_val,                              2),
        "CAGR (%)":                  round(strat_cagr * 100,                       2) if not np.isnan(strat_cagr) else np.nan,
        "Benchmark CAGR (%)":        round(bench_cagr * 100,                       2) if not np.isnan(bench_cagr) else np.nan,
        "Alpha vs Benchmark (%)":    round((strat_cagr - bench_cagr) * 100,        2) if not (np.isnan(strat_cagr) or np.isnan(bench_cagr)) else np.nan,
        "Sharpe Ratio":              round(sharpe_ratio(strat, rf_ser, rebal_months), 3),
        "Sortino Ratio":             round(sortino_ratio(strat, rf_ser, rebal_months=rebal_months), 3),
        "Annualised Volatility (%)": round(annualised_volatility(strat, rebal_months) * 100, 2),
        "Max Drawdown (%)":          round(max_drawdown(strat) * 100,              2),
        "Win Rate (%)":              round(win_rate(strat) * 100,                  2),
        "Worst Period Loss (%)":     round(float(strat.min()) * 100,               2),
        "Best Period Return (%)":    round(float(strat.max()) * 100,               2),
        "Num Periods":               len(strat),
        "Rebal Months":              rebal_months,
        "Periods Per Year":          round(_ppy(rebal_months), 4),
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
    Build a summary DataFrame comparing all strategy variants.

    Parameters
    ----------
    all_results : dict mapping variant_name → dict with keys:
                  "returns"         : pd.Series of periodic returns
                  "rebal_months"    : int  ← FIX: now required per-variant
                  "trigger_rates"   : pd.Series (optional)
    benchmark_returns : pd.Series of SPY monthly returns
    rf_returns        : pd.Series of risk-free rates (same freq as strategy)

    Returns
    -------
    pd.DataFrame  indexed by variant name, columns = metrics
    """
    rows = {}

    for variant_name, data in all_results.items():
        strat_ret   = data.get("returns",       pd.Series(dtype=float))
        trig_rate   = data.get("trigger_rates", None)
        # FIX: read per-variant rebal_months; fall back to 1 (safe default)
        rebal_mths  = data.get("rebal_months",  1)

        m = compute_all_metrics(
            strategy_returns       = strat_ret,
            benchmark_returns      = benchmark_returns,
            rf_returns             = rf_returns,
            rebal_months           = rebal_mths,      # ← THE KEY FIX
            stoploss_trigger_rates = trig_rate,
        )
        rows[variant_name] = m

    # Benchmark row (monthly, so rebal_months=1)
    bench_metrics = compute_all_metrics(
        strategy_returns       = benchmark_returns,
        benchmark_returns      = benchmark_returns,
        rf_returns             = rf_returns,
        rebal_months           = 1,
    )
    rows["SPY_Benchmark"] = bench_metrics

    df = pd.DataFrame(rows).T

    # Sort columns for readability
    preferred_order = [
        "CAGR (%)", "Benchmark CAGR (%)", "Alpha vs Benchmark (%)",
        "Total Return (%)", "Final Portfolio Value ($)",
        "Sharpe Ratio", "Sortino Ratio",
        "Annualised Volatility (%)", "Max Drawdown (%)",
        "Win Rate (%)", "Worst Period Loss (%)", "Best Period Return (%)",
        "Avg Stop-Loss Trigger Rate (%)",
        "Num Periods", "Rebal Months", "Periods Per Year",
    ]
    cols = [c for c in preferred_order if c in df.columns]
    extras = [c for c in df.columns if c not in cols]
    return df[cols + extras]
