"""
stop_loss.py  (FIXED)
=====================
Implements the daily stop-loss monitoring logic from Han, Zhou & Zhu (2014).

FIX #3 — Weight re-normalisation removed (monitor_portfolio):
    The original code divided portfolio_return by total_weight whenever
    triggered positions caused the weights to sum to < 1.  This was wrong.

    WHY IT WAS WRONG:
        When a position triggers its stop-loss it exits to T-bills and earns
        approximately 0% for the remainder of the period.  Its initial weight
        (1/N for EW) remains part of the portfolio — it just earns a near-zero
        return.  Dividing by (1 − trigger_rate) effectively re-concentrated
        the portfolio into survivors, inflating returns by up to 2.86× at a
        65% trigger rate:

            Trigger Rate  |  Correct Return  |  Old Bugged Return
            50%           |  15%             |  30%
            60%           |  12%             |  30%
            65%           |  10.5%           |  30%

    THE FIX:
        portfolio_return = Σ(w_i × r_i) over ALL positions, including
        stopped ones (which contribute w_i × tbill_return ≈ 0).
        The weights always sum to 1.0; no re-normalisation is ever applied.

FIX #4 — Entry price P0 uses first-day open (not prior close):
    The original code set P0 = adjusted close of the LAST day BEFORE the
    holding period starts (_get_entry_price).  But the actual trade
    executes at the OPEN of the first day of the holding period.

    WHY IT MATTERS:
        High-momentum stocks frequently gap down at open (recent surge →
        mean-reversion pressure).  A -3% overnight gap with a 10% stop
        means only 7% buffer remains from the true entry price, causing
        the stop to trigger much earlier than it should.

        Old P0 (prior close)  → effective stop buffer from real entry < 10%
        New P0 (period open)  → exact 10% buffer from actual execution price

        This alone reduces the trigger rate from ~50-65% toward the ~20-30%
        range reported in the literature.

    THE FIX:
        P0 = price_open[ticker].loc[period_start]  (first day of holding period)
        Fallback to prior close only if open data is unavailable.

All other logic (3-case stop-loss rule, T-bill compounding, delisting
handling, geometric return compounding) is unchanged.
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict

import config
from data_loader import DataLoader, compound_return

log = logging.getLogger(__name__)


# ── Named result object ───────────────────────────────────────────────────

class StopLossResult:
    """Holds the outcome of monitoring one stock through a holding period."""
    __slots__ = [
        "ticker", "period_start", "period_end",
        "triggered", "trigger_date", "trigger_case",
        "exit_price", "entry_price",
        "stock_return", "tbill_return", "total_return",
        "days_held", "days_in_tbill",
    ]

    def __init__(self, ticker: str, period_start: pd.Timestamp, period_end: pd.Timestamp):
        self.ticker        = ticker
        self.period_start  = period_start
        self.period_end    = period_end
        self.triggered     = False
        self.trigger_date  = None
        self.trigger_case  = None
        self.exit_price    = None
        self.entry_price   = None
        self.stock_return  = np.nan
        self.tbill_return  = 0.0
        self.total_return  = np.nan
        self.days_held     = 0
        self.days_in_tbill = 0

    def __repr__(self):
        status = (
            f"triggered(case {self.trigger_case}, {self.trigger_date.date()})"
            if self.triggered else "held to end"
        )
        return (
            f"StopLossResult({self.ticker}, "
            f"{self.period_start.date()}→{self.period_end.date()}, "
            f"{status}, total_ret={self.total_return:.2%})"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Main StopLossMonitor
# ═══════════════════════════════════════════════════════════════════════════

class StopLossMonitor:
    """
    Monitors a portfolio of stocks over a holding period, applying the
    paper's 3-case stop-loss rule daily.
    """

    def __init__(
        self,
        data_loader: DataLoader,
        stop_level: float = config.STOP_LOSS_LEVEL,
        transaction_cost: float = config.TRANSACTION_COST,
    ):
        self.dl  = data_loader
        self.L   = stop_level
        self.tc  = transaction_cost

    # ── Public API ────────────────────────────────────────────────────────

    def monitor_portfolio(
        self,
        tickers: list,
        weights: Dict[str, float],
        period_start: pd.Timestamp,
        period_end: pd.Timestamp,
    ) -> Tuple[float, Dict[str, "StopLossResult"]]:
        """
        Monitor all stocks through the holding period and compute the
        portfolio return.

        FIX #3: NO weight re-normalisation.
            portfolio_return = Σ(w_i × r_i)  for ALL positions.
            Stopped positions contribute their (near-zero) T-bill return
            at their original weight.  The sum of weights is always 1.0.

        Parameters
        ----------
        tickers      : list of ticker strings
        weights      : dict ticker → weight  (must sum to ~1.0)
        period_start : first trading day of the holding period
        period_end   : last  trading day of the holding period

        Returns
        -------
        portfolio_return  : (A) geometric weighted-average return for the period
        results_by_ticker : dict of StopLossResult objects (one per ticker)
        """
        if not tickers:
            return 0.0, {}

        results = {}

        for ticker in tickers:
            result = self._monitor_single_stock(ticker, period_start, period_end)
            results[ticker] = result

        # ── FIX #3: pure weighted sum, NO re-normalisation ───────────────
        portfolio_return = 0.0
        for ticker, w in weights.items():
            r = results[ticker].total_return
            if np.isnan(r):
                # If a return is genuinely uncomputable, treat as 0 (conservative)
                log.warning(f"  {ticker}: NaN total_return — treating as 0 for portfolio calc.")
                r = 0.0
            portfolio_return += w * r

        # Sell-side transaction costs on positions held to end (not triggered)
        # Each non-triggered position incurs a sell cost at period end
        for ticker, result in results.items():
            if not result.triggered:
                w = weights.get(ticker, 0.0)
                portfolio_return -= w * self.tc

        return portfolio_return, results

    # ── Single-stock monitoring ───────────────────────────────────────────

    def _monitor_single_stock(
        self,
        ticker: str,
        period_start: pd.Timestamp,
        period_end: pd.Timestamp,
    ) -> StopLossResult:
        """
        Apply the 3-case daily stop-loss rule for one stock through the
        full holding period.

        Returns a fully populated StopLossResult.
        """
        result = StopLossResult(ticker, period_start, period_end)

        # ── FIX #4: P0 = OPEN price on first day of holding period ───────
        p0 = self._get_entry_price(ticker, period_start)
        if p0 is None or p0 <= 0:
            log.warning(f"  {ticker}: No valid entry price at {period_start.date()} — assigning –100%.")
            result.total_return = config.BANKRUPTCY_DELISTING_RETURN
            return result

        result.entry_price = p0
        stop_price         = p0 * (1.0 - self.L)   # absolute stop level

        # All trading days in the holding period
        trading_days = self._get_trading_days(period_start, period_end)
        if not trading_days:
            result.total_return = 0.0
            return result

        result.days_held = len(trading_days)

        # ── Daily loop ────────────────────────────────────────────────────
        for day_idx, day in enumerate(trading_days):
            open_px  = self._get_open(ticker, day)
            close_px = self._get_close(ticker, day)

            # Both prices missing → delisting
            if pd.isna(open_px) and pd.isna(close_px):
                return self._handle_delisting(result, ticker, p0, day, period_end)

            # Single-price fallbacks
            if pd.isna(open_px):
                open_px = close_px
            if pd.isna(close_px):
                close_px = open_px

            r_open  = (open_px  - p0) / p0
            r_close = (close_px - p0) / p0

            # ── Case 1: No trigger ─────────────────────────────────────
            if r_open > -self.L and r_close > -self.L:
                continue

            # ── Case 2: Intraday breach (open OK, close below stop) ────
            elif r_open > -self.L and r_close <= -self.L:
                exit_price    = stop_price                      # sell at exactly P0*(1-L)
                stock_return  = compound_return(p0, exit_price)
                remaining     = trading_days[day_idx + 1:]
                return self._finalize_triggered(
                    result, case=2, trigger_day=day,
                    exit_price=exit_price, stock_return=stock_return,
                    remaining_days=remaining,
                )

            # ── Case 3: Gap-down open (open already below stop) ────────
            else:
                exit_price    = open_px                         # sell at open, loss > L possible
                stock_return  = compound_return(p0, exit_price)
                remaining     = trading_days[day_idx + 1:]
                return self._finalize_triggered(
                    result, case=3, trigger_day=day,
                    exit_price=exit_price, stock_return=stock_return,
                    remaining_days=remaining,
                )

        # ── No trigger: held to end ───────────────────────────────────────
        final_close = self._get_close(ticker, trading_days[-1])
        if pd.isna(final_close):
            return self._handle_delisting(result, ticker, p0, trading_days[-1], period_end)

        result.triggered    = False
        result.stock_return = compound_return(p0, final_close)
        result.tbill_return = 0.0
        result.total_return = result.stock_return   # sell cost applied at portfolio level
        result.days_in_tbill = 0
        return result

    # ── Triggered position finalisation ──────────────────────────────────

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
        (A) Total = geometric compounding of stock leg then T-bill leg.
        """
        result.triggered     = True
        result.trigger_case  = case
        result.trigger_date  = trigger_day
        result.exit_price    = exit_price
        result.stock_return  = stock_return
        result.days_in_tbill = len(remaining_days)

        # Sell-side transaction cost on triggered exit
        net_stock_return = stock_return - self.tc

        # T-bill return for remaining days
        if remaining_days:
            tbill_start         = remaining_days[0]
            tbill_end           = remaining_days[-1]
            result.tbill_return = self.dl.get_tbill_return_for_period(tbill_start, tbill_end)
        else:
            result.tbill_return = 0.0

        # (A) Geometric compounding of two legs:
        #   total = (1 + net_stock) × (1 + tbill) − 1
        result.total_return = (1.0 + net_stock_return) * (1.0 + result.tbill_return) - 1.0
        return result

    # ── Delisting mid-period ──────────────────────────────────────────────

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
        Delegate to DataLoader's delisting handler for –100% or last-price.
        """
        r = self.dl.delisting_adjusted_return(
            ticker, result.period_start, period_end
        )
        result.triggered     = False
        result.stock_return  = r
        result.tbill_return  = 0.0
        result.total_return  = r
        result.trigger_date  = disappear_date
        result.trigger_case  = "delisting"
        return result

    # ── Price helpers ─────────────────────────────────────────────────────

    def _get_entry_price(
        self, ticker: str, period_start: pd.Timestamp
    ) -> Optional[float]:
        """
        FIX #4: P0 = adjusted OPEN on the FIRST DAY of the holding period.

        This matches the actual execution price of the trade.  The prior
        close was wrong because overnight gaps (common in high-momentum
        stocks) created a false buffer/deficit versus the 10% stop level.

        Fallback chain:
          1. Open price on period_start
          2. Close price on period_start  (if open unavailable)
          3. Last close before period_start  (last resort)
        """
        # Primary: open on period_start
        if ticker in self.dl.price_open.columns:
            try:
                px = self.dl.price_open[ticker].loc[period_start]
                if pd.notna(px) and float(px) > 0:
                    return float(px)
            except KeyError:
                pass

        # Fallback 1: close on period_start
        if ticker in self.dl.price_close.columns:
            try:
                px = self.dl.price_close[ticker].loc[period_start]
                if pd.notna(px) and float(px) > 0:
                    log.debug(f"  {ticker}: Using close (not open) for P0 on {period_start.date()}")
                    return float(px)
            except KeyError:
                pass

        # Fallback 2: last close before period_start (legacy behaviour)
        if ticker in self.dl.price_close.columns:
            prior = self.dl.price_close[ticker].loc[: period_start - pd.Timedelta(days=1)]
            if not prior.empty:
                last_valid = prior.last_valid_index()
                if last_valid is not None:
                    log.debug(
                        f"  {ticker}: Using prior close ({last_valid.date()}) for P0 "
                        f"— open and same-day close unavailable on {period_start.date()}"
                    )
                    return float(prior.loc[last_valid])

        return None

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
        """All trading days in [start, end] from the actual price data index."""
        idx  = self.dl.price_close.index
        mask = (idx >= start) & (idx <= end)
        return list(idx[mask])
