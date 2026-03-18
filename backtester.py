"""
backtester.py
=============
Main backtest engine.  Runs all strategy variants:
  Lookback periods × Weighting schemes × Rebalancing frequencies × Portfolio sizes.

For each variant:
  1. Determine rebalancing dates for the full sample.
  2. At each rebalancing date:
     a. Select Top-N momentum winners (momentum_ranker).
     b. Compute portfolio weights (portfolio).
     c. Monitor daily through the holding period (stop_loss).
     d. Record period return, stop-loss trigger rate, equity value.
  3. Collect monthly return series for performance reporting.

(A) All returns are geometric throughout.
(B) Point-in-time S&P 500 universe used at each ranking date.
(C) Delisting returns applied within the stop-loss monitor.
"""

import logging
import itertools
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import os

import config
from data_loader import DataLoader
from momentum_ranker import MomentumRanker
from portfolio import PortfolioConstructor
from stop_loss import StopLossMonitor
from performance import equity_curve

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Variant descriptor
# ═══════════════════════════════════════════════════════════════════════════

class VariantConfig:
    """Describes one of the strategy variants."""

    def __init__(
        self,
        lookback_label: str,   # "6M" or "12M"
        weight_scheme: str,    # "EW" or "VW"
        rebal_label: str,      # "3M", "6M", "9M", "12M"
        top_n: int,            # 15, 30, 50
    ):
        self.lookback_label  = lookback_label
        self.lookback_months = config.LOOKBACK_MONTHS[lookback_label]
        self.weight_scheme   = weight_scheme
        self.rebal_label     = rebal_label
        self.rebal_months    = config.REBALANCE_MONTHS[rebal_label]
        self.top_n           = top_n
        self.name            = f"Top{top_n}_{lookback_label}_{weight_scheme}_{rebal_label}"

    def __repr__(self):
        return f"Variant({self.name})"


def build_all_variants() -> List[VariantConfig]:
    """Generate all strategy variants based on config lists."""
    variants = []
    for top_n, lb, ws, rb in itertools.product(
        config.TOP_N_LIST,
        config.LOOKBACK_MONTHS.keys(),
        config.WEIGHTING_SCHEMES,
        config.REBALANCE_MONTHS.keys(),
    ):
        variants.append(VariantConfig(lb, ws, rb, top_n))
    return variants


# ═══════════════════════════════════════════════════════════════════════════
# Holding period date utilities
# ═══════════════════════════════════════════════════════════════════════════

def get_rebalancing_dates(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    rebal_months: int,
) -> List[pd.Timestamp]:
    """
    Generate a list of rebalancing dates spaced rebal_months apart,
    aligned to the first business day of each rebalancing month.
    """
    dates = []
    current = start_date + pd.offsets.BMonthBegin(0)   # snap to first business day
    while current <= end_date:
        dates.append(current)
        current = current + pd.DateOffset(months=rebal_months)
        current = current + pd.offsets.BMonthBegin(0)
    return dates


def get_holding_period_end(
    period_start: pd.Timestamp,
    rebal_months: int,
    price_index: pd.DatetimeIndex,
) -> pd.Timestamp:
    """
    Return the last trading day of the holding period
    (one day before the next rebalancing date).
    """
    next_rebal = period_start + pd.DateOffset(months=rebal_months)
    next_rebal = next_rebal + pd.offsets.BMonthBegin(0)
    # Last trading day BEFORE next rebalancing
    prior_days = price_index[price_index < next_rebal]
    if prior_days.empty:
        return period_start
    return prior_days[-1]


# ═══════════════════════════════════════════════════════════════════════════
# Single-variant backtest
# ═══════════════════════════════════════════════════════════════════════════

class VariantBacktest:
    """Runs the full backtest for a single strategy variant."""

    def __init__(
        self,
        variant: VariantConfig,
        data_loader: DataLoader,
    ):
        self.v       = variant
        self.dl      = data_loader
        self.ranker  = MomentumRanker(data_loader)
        self.portcon = PortfolioConstructor(data_loader)
        self.monitor = StopLossMonitor(data_loader)

    def run(
        self,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        initial_capital: float = config.INITIAL_CAPITAL,
    ) -> dict:
        """
        Execute the full backtest for this variant.

        Returns
        -------
        dict with:
          "returns"          : pd.Series of period returns (indexed by period start)
          "trigger_rates"    : pd.Series of stop-loss trigger rates
          "equity_curve"     : pd.Series of portfolio value over time
          "period_details"   : list of per-period detail dicts
          "variant_name"     : str
        """
        log.info(f"\n{'─'*55}")
        log.info(f"Running variant: {self.v.name}")
        log.info(f"  Top {self.v.top_n} | Lookback: {self.v.lookback_months}M | Weight: {self.v.weight_scheme} | Rebal: {self.v.rebal_months}M")

        rebal_dates = get_rebalancing_dates(start_date, end_date, self.v.rebal_months)
        if len(rebal_dates) < 2:
            log.warning(f"  Not enough rebalancing dates for {self.v.name}")
            return self._empty_result()

        period_returns      = {}
        trigger_rates       = {}
        portfolio_values    = {start_date: initial_capital}
        current_capital     = initial_capital
        period_details      = []

        for i, period_start in enumerate(rebal_dates):
            if period_start >= end_date:
                break

            # Holding period end = day before next rebalancing (or end_date)
            if i + 1 < len(rebal_dates):
                period_end = get_holding_period_end(
                    period_start, self.v.rebal_months, self.dl.price_close.index
                )
            else:
                period_end = end_date

            if period_end <= period_start:
                continue

            # ── Step 1: Select winners ─────────────────────────────────
            winners, scores = self.ranker.select_winners(
                rebalance_date  = period_start,
                lookback_months = self.v.lookback_months,
                top_n           = self.v.top_n, # Uses variant-specific top_n
            )

            if not winners:
                log.warning(f"  {period_start.date()}: No winners — holding T-bill.")
                tbill_ret = self.dl.get_tbill_return_for_period(period_start, period_end)
                period_returns[period_start] = tbill_ret
                trigger_rates[period_start]  = 0.0
                current_capital *= (1.0 + tbill_ret)
                portfolio_values[period_end]  = current_capital
                continue

            # ── Step 2: Compute weights ────────────────────────────────
            weights = self.portcon.compute_weights(
                tickers        = winners,
                rebalance_date = period_start,
                scheme         = self.v.weight_scheme,
            )

            # ── Step 3: Deduct buy-side transaction costs ──────────────
            buy_cost = len(winners) * config.TRANSACTION_COST * (1.0 / len(winners))
            capital_after_costs = current_capital * (1.0 - buy_cost)

            # ── Step 4: Monitor stop-loss through holding period ───────
            period_return, stock_results = self.monitor.monitor_portfolio(
                tickers      = winners,
                weights      = weights,
                period_start = period_start,
                period_end   = period_end,
            )

            # ── Step 5: Record results ─────────────────────────────────
            period_returns[period_start] = period_return

            n_triggered = sum(1 for r in stock_results.values() if r.triggered)
            trigger_rate = n_triggered / len(winners) if winners else 0.0
            trigger_rates[period_start] = trigger_rate

            # (A) Compound the capital
            current_capital = capital_after_costs * (1.0 + period_return)
            portfolio_values[period_end] = current_capital

            period_details.append({
                "period_start":    period_start,
                "period_end":      period_end,
                "winners":         winners,
                "weights":         weights,
                "period_return":   period_return,
                "trigger_rate":    trigger_rate,
                "capital_end":     current_capital,
                "n_triggered":     n_triggered,
            })

            log.debug(
                f"  {period_start.date()} → {period_end.date()}: "
                f"return={period_return:.2%}, "
                f"triggered={n_triggered}/{len(winners)}, "
                f"capital=${current_capital:,.0f}"
            )

        returns_series = pd.Series(period_returns, name=self.v.name)
        trigger_series = pd.Series(trigger_rates,  name=f"{self.v.name}_trigger_rate")
        eq_series      = pd.Series(portfolio_values).sort_index()

        log.info(
            f"  DONE: {len(returns_series)} periods, "
            f"final capital=${current_capital:,.0f}, "
            f"total return={(current_capital/initial_capital - 1):.1%}"
        )

        return {
            "returns":        returns_series,
            "trigger_rates":  trigger_series,
            "equity_values":  eq_series,
            "period_details": period_details,
            "variant_name":   self.v.name,
            "final_capital":  current_capital,
            "rebal_months":   self.v.rebal_months,   # FIX: needed by performance.py
        }

    def _empty_result(self) -> dict:
        return {
            "returns":        pd.Series(dtype=float, name=self.v.name),
            "trigger_rates":  pd.Series(dtype=float),
            "equity_values":  pd.Series(dtype=float),
            "period_details": [],
            "variant_name":   self.v.name,
            "final_capital":  config.INITIAL_CAPITAL,
            "rebal_months":   self.v.rebal_months,   # FIX: needed by performance.py
        }


# ═══════════════════════════════════════════════════════════════════════════
# Master Backtester: runs all variants
# ═══════════════════════════════════════════════════════════════════════════

class MasterBacktester:
    """
    Runs strategy variants and collects results for comparison.
    Also computes benchmark (SPY buy-and-hold) returns.
    """

    def __init__(self, data_loader: DataLoader):
        self.dl       = data_loader
        self.variants = build_all_variants()
        self.results: Dict[str, dict] = {}

    def run_all(
        self,
        start_date: Optional[pd.Timestamp] = None,
        end_date:   Optional[pd.Timestamp] = None,
        save_dir:   str = config.RESULTS_DIR,
    ) -> Dict[str, dict]:
        """
        Execute all variants sequentially with a progress bar.

        Returns
        -------
        dict mapping variant_name → result_dict
        """
        start = start_date or pd.Timestamp(config.START_DATE)
        end   = end_date   or pd.Timestamp.today()

        log.info("=" * 60)
        log.info(f"MASTER BACKTEST — {len(self.variants)} variants")
        log.info(f"Period: {start.date()} → {end.date()}")
        log.info("=" * 60)

        os.makedirs(save_dir, exist_ok=True)

        for variant in tqdm(self.variants, desc="Running variants"):
            vbt = VariantBacktest(variant, self.dl)
            result = vbt.run(start, end)
            self.results[variant.name] = result

            # Save per-variant returns to CSV incrementally
            ret_path = os.path.join(save_dir, f"returns_{variant.name}.csv")
            result["returns"].to_csv(ret_path, header=True)

        # Compute benchmark returns
        self._compute_benchmark_returns(start, end)

        log.info("\nAll variants complete.")
        return self.results

    def _compute_benchmark_returns(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> None:
        """
        Compute monthly buy-and-hold SPY returns as benchmark.
        (A) Geometric period returns: (P_end / P_start) - 1.
        """
        spy = self.dl.benchmark.loc[start:end].dropna()
        if spy.empty:
            log.warning("SPY benchmark data unavailable.")
            self.results["SPY_Benchmark"] = {
                "returns":       pd.Series(dtype=float),
                "equity_values": pd.Series(dtype=float),
            }
            return

        # Resample to monthly (last trading day of each month)
        spy_monthly = spy.resample("BME").last()
        spy_returns = spy_monthly.pct_change().dropna()
        spy_returns.name = "SPY_Benchmark"

        spy_equity  = config.INITIAL_CAPITAL * (1 + spy_returns).cumprod()

        self.results["SPY_Benchmark"] = {
            "returns":       spy_returns,
            "equity_values": spy_equity,
            "variant_name":  "SPY_Benchmark",
            "final_capital": float(spy_equity.iloc[-1]) if not spy_equity.empty else config.INITIAL_CAPITAL,
        }
        log.info(
            f"SPY benchmark: {len(spy_returns)} monthly observations, "
            f"final value=${self.results['SPY_Benchmark']['final_capital']:,.0f}"
        )

    def get_all_returns(self) -> pd.DataFrame:
        """
        Return a DataFrame with all variant return series aligned on the same index.
        Columns = variant names, rows = periods.
        """
        series_dict = {}
        for name, data in self.results.items():
            if "returns" in data and not data["returns"].empty:
                series_dict[name] = data["returns"]
        if not series_dict:
            return pd.DataFrame()
        return pd.DataFrame(series_dict)

    def get_all_equity_curves(self) -> pd.DataFrame:
        """Return DataFrame of equity curves for all variants."""
        series_dict = {}
        for name, data in self.results.items():
            if "equity_values" in data and not data["equity_values"].empty:
                series_dict[name] = data["equity_values"]
        if not series_dict:
            return pd.DataFrame()
        return pd.DataFrame(series_dict)
