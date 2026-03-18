"""
universe.py
===========
Filters the investable universe at any given ranking date by applying:
  1. S&P 500 constituent membership (point-in-time from DataLoader).
  2. Minimum price filter (config.MIN_STOCK_PRICE).
  3. Minimum data availability filter (enough history for lookback).
  4. Liquidity filter (optional: exclude if price data missing >20% of days).
"""

import logging
import numpy as np
import pandas as pd
from typing import List

import config
from data_loader import DataLoader

log = logging.getLogger(__name__)


class UniverseFilter:
    """
    At each rebalancing date, returns the list of tickers eligible
    for momentum ranking after all filters are applied.
    """

    # Require at least this fraction of trading days to have valid price data
    MIN_DATA_COVERAGE = 0.80

    def __init__(self, data_loader: DataLoader):
        self.dl = data_loader

    def get_eligible_tickers(
        self,
        ranking_date: pd.Timestamp,
        lookback_months: int,
    ) -> List[str]:
        """
        Return list of tickers eligible for momentum ranking on ranking_date.

        Parameters
        ----------
        ranking_date    : last day of the ranking window (= t-2 month end)
        lookback_months : how many months back to start the cumulative return window
        """
        # 1. S&P 500 members on the ranking date (point-in-time, survivorship corrected)
        members = self.dl.get_constituents_at(ranking_date)
        if not members:
            log.warning(f"No S&P 500 members found for {ranking_date.date()}")
            return []

        # Define the start of the lookback window
        window_start = ranking_date - pd.DateOffset(months=lookback_months)

        eligible = []
        price_close = self.dl.price_close

        for ticker in members:
            # Filter: ticker must exist in our price data
            if ticker not in price_close.columns:
                continue

            series = price_close[ticker]

            # Filter: minimum price (config.MIN_STOCK_PRICE) on ranking date
            px_on_date = series.asof(ranking_date)
            if pd.isna(px_on_date) or px_on_date < config.MIN_STOCK_PRICE:
                continue

            # Filter: sufficient data in the lookback window
            window_data = series.loc[window_start:ranking_date].dropna()
            expected_days = np.busday_count(
                window_start.date(), ranking_date.date()
            )
            if expected_days > 0:
                coverage = len(window_data) / expected_days
                if coverage < self.MIN_DATA_COVERAGE:
                    continue

            eligible.append(ticker)

        log.debug(
            f"Universe on {ranking_date.date()}: "
            f"{len(members)} members → {len(eligible)} eligible after filters."
        )
        return eligible
