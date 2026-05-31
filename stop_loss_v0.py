"""
stop_loss.py
============
Implements the daily stop-loss monitoring logic from Han, Zhou & Zhu (2014),
Section 2 exactly:

  Let P0 = adjusted close on the last day of the previous month
           (portfolio formation date).

  Each trading day t in the holding period, compute:
    R_open  = (Open_t  - P0) / P0
    R_close = (Close_t - P0) / P0

  Case 1: R_open > -L  AND  R_close > -L  → HOLD, check next day
  Case 2: R_open > -L  AND  R_close ≤ -L  → SELL at exactly P0*(1-L) intraday
  Case 3: R_open ≤ -L                      → SELL at Open_t (gap-down)

  After trigger: proceeds park in T-bill for remainder of holding period.

  (A) All returns are geometric (compound).
  (C) If price data ends before the holding period ends (delisting),
      the delisting handler is invoked.
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict

import config
from data_loader import DataLoader, compound_return

log = logging.getLogger(__name__)


# ── Named result tuple ────────────────────────────────────────────────────

class StopLossResult:
    """Holds the outcome of monitoring one stock through a holding period."""
    __slots__ = [
        "ticker",
        "period_start",
        "period_end",
        "triggered",
        "trigger_date",
        "trigger_case",       # 1, 2, or 3
        "exit_price",
        "entry_price",
        "stock_return",       # compound return on the stock leg
        "tbill_return",       # compound return on T-bill leg (after trigger)
        "total_return",       # (A) geometric total for the full period
        "days_held",
        "days_in_tbill",
    ]

    def __init__(self, ticker: str, period_start: pd.Timestamp, period_end: pd.Timestamp):
        self.ticker       = ticker
        self.period_start = period_start
        self.period_end   = period_end
        self.triggered    = False
        self.trigger_date = None
        self.trigger_case = None
        self.exit_price   = None
        self.entry_price  = None
        self.stock_return = np.nan
        self.tbill_return = 0.0
        self.total_return = np.nan
        self.days_held    = 0
        self.days_in_tbill= 0

    def __repr__(self):
        status = (
            f"triggered(case {self.trigger_case}, {self.trigger_date.date()})"
            if self.triggered else "held to end"
        )
        return (
            f"StopLossResult({self.ticker}, {self.period_start.date()}→"
            f"{self.period_end.date()}, {status}, "
            f"total_ret={self.total_return:.2%})"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Main StopLossMonitor
# ═══════════════════════════════════════════════════════════════════════════

class StopLossMonitor:
    """
    Monitors a portfolio of stocks over a holding period,
    applying the paper's 3-case stop-loss rule daily.
    """

    def __init__(
        self,
        data_loader: DataLoader,
        stop_level: float = config.STOP_LOSS_LEVEL,
        transaction_cost: float = config.TRANSACTION_COST,
    ):
        self.dl              = data_loader
        self.L               = stop_level
        self.tc              = transaction_cost

    # ── Public API ────────────────────────────────────────────────────────

    def monitor_portfolio(
        self,
        tickers: list,
        weights: Dict[str, float],
        period_start: pd.Timestamp,
        period_end: pd.Timestamp,
    ) -> Tuple[float, Dict[str, StopLossResult]]:
        """
        Monitor all stocks in the portfolio through the holding period.

        Parameters
        ----------
        tickers      : list of ticker strings
        weights      : dict ticker → weight (must sum to 1)
        period_start : first trading day of the holding period
        period_end   : last  trading day of the holding period

        Returns
        -------
        portfolio_return : (A) geometric portfolio return for the period
        results_by_ticker: dict of StopLossResult objects
        """
        results = {}
        position_returns = {}

        for ticker in tickers:
            result = self._monitor_single_stock(ticker, period_start, period_end)
            results[ticker] = result
            position_returns[ticker] = result.total_return

        # (A) Geometric portfolio return = weighted sum of position returns
        # (correct because each position's return is already geometric)
        portfolio_return = 0.0
        total_weight = 0.0
        for ticker, w in weights.items():
            r = position_returns.get(ticker, np.nan)
            if not np.isnan(r):
                portfolio_return += w * r
                total_weight += w

        if total_weight > 0 and abs(total_weight - 1.0) > 0.01:
            # Re-normalise if some positions had NaN returns
            portfolio_return /= total_weight

        # Deduct sell-side transaction costs at period end on non-triggered positions
        n_not_triggered = sum(1 for r in results.values() if not r.triggered)
        sell_cost = n_not_triggered * self.tc / len(tickers) if tickers else 0
        portfolio_return -= sell_cost

        return portfolio_return, results

    # ── Single-stock monitoring ───────────────────────────────────────────

    def _monitor_single_stock(
        self,
        ticker: str,
        period_start: pd.Timestamp,
        period_end: pd.Timestamp,
    ) -> StopLossResult:
        """
        Apply the 3-case daily stop-loss rule for one stock.
        Returns a populated StopLossResult.
        """
        result = StopLossResult(ticker, period_start, period_end)

        # Entry price P0 = adjusted close on the last day of the previous month
        # (= last trading day BEFORE period_start)
        p0 = self._get_entry_price(ticker, period_start)
        if p0 is None or p0 <= 0:
            log.warning(f"  {ticker}: No valid entry price — skipping.")
            result.total_return = config.BANKRUPTCY_DELISTING_RETURN
            return result

        result.entry_price = p0
        stop_price = p0 * (1.0 - self.L)   # threshold price

        # Get daily trading dates in the holding period
        trading_days = self._get_trading_days(period_start, period_end)
        if not trading_days:
            result.total_return = 0.0
            return result

        result.days_held = len(trading_days)

        # ── Daily loop ────────────────────────────────────────────────────
        for day in trading_days:
            open_px  = self._get_open(ticker, day)
            close_px = self._get_close(ticker, day)

            # Handle missing data (possible delisting)
            if pd.isna(open_px) and pd.isna(close_px):
                # Stock has disappeared — invoke delisting logic
                return self._handle_delisting(result, ticker, p0, day, period_end)

            # Use close as fallback if open unavailable
            if pd.isna(open_px):
                open_px = close_px
            if pd.isna(close_px):
                close_px = open_px

            r_open  = (open_px  - p0) / p0
            r_close = (close_px - p0) / p0

            # ── Case 1: No trigger ─────────────────────────────────────
            if r_open > -self.L and r_close > -self.L:
                continue   # Hold, check next day

            # ── Case 2: Intraday trigger (open OK, close breaches) ─────
            elif r_open > -self.L and r_close <= -self.L:
                exit_price  = stop_price         # sell exactly at stop level
                exit_return = compound_return(p0, exit_price)
                return self._finalize_triggered(
                    result, case=2, trigger_day=day,
                    exit_price=exit_price, stock_return=exit_return,
                    remaining_days=trading_days[trading_days.index(day) + 1:],
                )

            # ── Case 3: Gap-down open (open already below stop) ────────
            else:  # r_open <= -self.L
                exit_price  = open_px            # sell at open (may exceed -10%)
                exit_return = compound_return(p0, exit_price)
                return self._finalize_triggered(
                    result, case=3, trigger_day=day,
                    exit_price=exit_price, stock_return=exit_return,
                    remaining_days=trading_days[trading_days.index(day) + 1:],
                )

        # ── No trigger: held to end of period ────────────────────────────
        final_close = self._get_close(ticker, trading_days[-1])
        if pd.isna(final_close):
            # Delisting at the very end
            return self._handle_delisting(result, ticker, p0, trading_days[-1], period_end)

        result.triggered    = False
        result.stock_return = compound_return(p0, final_close)
        result.tbill_return = 0.0
        # (A) Total = stock return (no T-bill needed)
        result.total_return = result.stock_return
        result.days_in_tbill = 0
        return result

    # ── Helper: finalise a triggered result ───────────────────────────────

    def _finalize_triggered(
        self,
        result: StopLossResult,
        case: int,
        trigger_day: pd.Timestamp,
        exit_price: float,
        stock_return: float,
        remaining_days: list,
    ) -> StopLossResult:
        """
        Record trigger details and compute T-bill return for remainder.
        (A) Total return = geometric compounding of stock leg then T-bill leg.
        """
        result.triggered    = True
        result.trigger_case = case
        result.trigger_date = trigger_day
        result.exit_price   = exit_price
        result.stock_return = stock_return
        result.days_in_tbill = len(remaining_days)

        # Deduct sell-side transaction cost on triggered exit
        net_stock_return = stock_return - self.tc

        # Compute T-bill return for remaining days
        if remaining_days:
            tbill_start = remaining_days[0]
            tbill_end   = remaining_days[-1]
            result.tbill_return = self.dl.get_tbill_return_for_period(
                tbill_start, tbill_end
            )
        else:
            result.tbill_return = 0.0

        # (A) Geometric compounding of two legs:
        # total = (1 + net_stock) × (1 + tbill) - 1
        result.total_return = (
            (1.0 + net_stock_return) * (1.0 + result.tbill_return) - 1.0
        )
        return result

    # ── Handle delisting mid-period ───────────────────────────────────────

    def _handle_delisting(
        self,
        result: StopLossResult,
        ticker: str,
        p0: float,
        disappear_date: pd.Timestamp,
        period_end: pd.Timestamp,
    ) -> StopLossResult:
        """
        (C) Stock disappeared mid-holding-period.
        Classify and apply delisting return.
        """
        r = self.dl.delisting_adjusted_return(
            ticker, result.period_start, period_end
        )
        result.triggered    = False   # Not a user stop — delisting event
        result.stock_return = r
        result.tbill_return = 0.0
        result.total_return = r
        result.trigger_date = disappear_date
        result.trigger_case = "delisting"
        return result

    # ── Price/date helpers ────────────────────────────────────────────────

    def _get_entry_price(
        self, ticker: str, period_start: pd.Timestamp
    ) -> Optional[float]:
        """
        P0 = adjusted close on the last trading day BEFORE period_start.
        """
        if ticker not in self.dl.price_close.columns:
            return None
        # Get close of previous business day
        prev_day_closes = self.dl.price_close[ticker].loc[:period_start - pd.Timedelta(days=1)]
        if prev_day_closes.empty:
            return None
        last_valid = prev_day_closes.last_valid_index()
        if last_valid is None:
            return None
        return float(prev_day_closes.loc[last_valid])

    def _get_open(self, ticker: str, date: pd.Timestamp) -> float:
        """Adjusted open price for a ticker on a specific date."""
        if ticker not in self.dl.price_open.columns:
            return np.nan
        try:
            val = self.dl.price_open[ticker].loc[date]
            return float(val) if pd.notna(val) else np.nan
        except KeyError:
            return np.nan

    def _get_close(self, ticker: str, date: pd.Timestamp) -> float:
        """Adjusted close price for a ticker on a specific date."""
        if ticker not in self.dl.price_close.columns:
            return np.nan
        try:
            val = self.dl.price_close[ticker].loc[date]
            return float(val) if pd.notna(val) else np.nan
        except KeyError:
            return np.nan

    def _get_trading_days(
        self, start: pd.Timestamp, end: pd.Timestamp
    ) -> list:
        """
        All trading days in [start, end] based on the actual price data index.
        """
        idx = self.dl.price_close.index
        mask = (idx >= start) & (idx <= end)
        return list(idx[mask])
