"""
momentum_ranker.py
==================
Computes momentum scores and selects the Top-N winner stocks.

Design choices (faithful to Han, Zhou & Zhu 2014):
  • Lookback window : t-7 to t-2 (6M) or t-13 to t-2 (12M)
                      i.e. SKIP the most recent month (t-1) to avoid reversal.
  • Return measure  : (A) Geometric (compound) cumulative return.
                          R = (P_end / P_start) - 1  where prices are
                          month-end adjusted closes.
  • Delisting       : (C) If a stock was delisted inside the lookback window,
                          its cumulative return is delisting-adjusted.
  • Selection       : Top N by cumulative return from eligible universe.
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict

import config
from data_loader import DataLoader, compound_return
from universe import UniverseFilter

log = logging.getLogger(__name__)


class MomentumRanker:
    """
    Ranks eligible stocks by lookback cumulative return and returns
    the top-N winners at any given rebalancing date.
    """

    def __init__(self, data_loader: DataLoader):
        self.dl      = data_loader
        self.universe = UniverseFilter(data_loader)

    # ── Public API ────────────────────────────────────────────────────────

    def select_winners(
        self,
        rebalance_date: pd.Timestamp,
        lookback_months: int,
        top_n: int, # Removed default value that was causing AttributeError
    ) -> Tuple[List[str], pd.Series]:
        """
        Select the top-N momentum winners for a rebalancing date.

        Parameters
        ----------
        rebalance_date  : first trading day of the new holding period
                          (portfolio is formed at end-of-month t-1,
                           held starting month t).
        lookback_months : 6 or 12 (months for cumulative return)
        top_n           : number of stocks to select

        Returns
        -------
        winners : list of ticker strings (length = top_n)
        scores  : pd.Series of momentum scores for all ranked tickers
        """
        # Convention (following the paper):
        #   ranking_end   = last trading day of month t-2
        #   ranking_start = last trading day of month t-(lookback+2)
        #                   (skip month t-1 between ranking and holding)
        #
        # If rebalance_date is the first day of month t, then:
        #   - "skip month"  = month t-1 (not included in ranking)
        #   - ranking ends  = end of month t-2
        #   - ranking starts= end of month t-(lookback+2)

        ranking_end   = self._month_end_offset(rebalance_date, -2)   # t-2 end
        ranking_start = self._month_end_offset(rebalance_date, -(lookback_months + 2))

        log.debug(
            f"Ranking window: {ranking_start.date()} → {ranking_end.date()} "
            f"(rebalance: {rebalance_date.date()})"
        )

        # Get eligible universe at the ranking end date
        eligible = self.universe.get_eligible_tickers(ranking_end, lookback_months)
        if not eligible:
            log.warning(f"No eligible tickers at {ranking_end.date()}!")
            return [], pd.Series(dtype=float)

        # Compute (A) geometric cumulative returns with (C) delisting adjustment
        scores = self._compute_scores(eligible, ranking_start, ranking_end)
        scores = scores.dropna().sort_values(ascending=False)

        if scores.empty:
            log.warning(f"All scores are NaN at {ranking_end.date()}")
            return [], pd.Series(dtype=float)

        winners = scores.index[:top_n].tolist()

        log.info(
            f"  [{rebalance_date.date()}] lookback={lookback_months}M: "
            f"{len(eligible)} eligible → top {len(winners)} winners selected. "
            f"Score range: [{scores.iloc[-1]:.2%}, {scores.iloc[0]:.2%}]"
        )

        return winners, scores

    # ── Private helpers ───────────────────────────────────────────────────

    def _compute_scores(
        self,
        tickers: List[str],
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.Series:
        """
        (A) Geometric cumulative return for each ticker over [start, end].
        (C) Delisting-adjusted via DataLoader.compute_cumulative_return().
        """
        scores = {}
        for ticker in tickers:
            r = self.dl.compute_cumulative_return(
                ticker, start, end, delisting_adjust=True
            )
            scores[ticker] = r

        return pd.Series(scores, name="momentum_score")

    @staticmethod
    def _month_end_offset(date: pd.Timestamp, n_months: int) -> pd.Timestamp:
        """
        Return the last business day of the month that is n_months before/after date.
        n_months = -2 → two months before date's month.
        """
        target = date + pd.DateOffset(months=n_months)
        # Roll to month end (last business day)
        month_end = target + pd.offsets.BMonthEnd(0)
        return month_end
