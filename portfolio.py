"""
portfolio.py
============
Constructs Equal-Weighted (EW) and Value-Weighted (VW) portfolios
from a list of winner tickers at a rebalancing date.

Returns a dict mapping ticker → weight (weights sum to 1.0).
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Dict

import config
from data_loader import DataLoader

log = logging.getLogger(__name__)


class PortfolioConstructor:
    """
    Given a list of winner tickers and a rebalancing date,
    compute the portfolio weights under EW or VW scheme.
    """

    def __init__(self, data_loader: DataLoader):
        self.dl = data_loader

    def compute_weights(
        self,
        tickers: List[str],
        rebalance_date: pd.Timestamp,
        scheme: str = "EW",
    ) -> Dict[str, float]:
        """
        Parameters
        ----------
        tickers        : list of winner tickers
        rebalance_date : date on which portfolio is formed
        scheme         : "EW" (equal) or "VW" (value / market-cap weighted)

        Returns
        -------
        dict  ticker → weight  (weights sum to ~1.0)
        """
        if not tickers:
            return {}

        if scheme == "EW":
            return self._equal_weights(tickers)
        elif scheme == "VW":
            return self._value_weights(tickers, rebalance_date)
        else:
            raise ValueError(f"Unknown weighting scheme: {scheme}. Use 'EW' or 'VW'.")

    # ── Weighting schemes ─────────────────────────────────────────────────

    def _equal_weights(self, tickers: List[str]) -> Dict[str, float]:
        """Each stock receives an equal fraction of portfolio capital."""
        w = 1.0 / len(tickers)
        return {t: w for t in tickers}

    def _value_weights(
        self,
        tickers: List[str],
        rebalance_date: pd.Timestamp,
    ) -> Dict[str, float]:
        """
        Weights proportional to market cap on the rebalancing date.
        Market cap = shares_outstanding × adjusted_close (from DataLoader).

        Falls back to equal-weighting for any ticker missing market cap data.
        """
        mcap = {}
        for t in tickers:
            if t in self.dl.market_caps.columns:
                m = self.dl.market_caps[t].asof(rebalance_date)
                if pd.notna(m) and m > 0:
                    mcap[t] = float(m)
                else:
                    # Fallback: use price as proxy for market cap
                    px = self.dl.price_close[t].asof(rebalance_date) if t in self.dl.price_close.columns else np.nan
                    mcap[t] = float(px) if pd.notna(px) else 0.0
            else:
                px = self.dl.price_close[t].asof(rebalance_date) if t in self.dl.price_close.columns else np.nan
                mcap[t] = float(px) if pd.notna(px) else 0.0

        total = sum(mcap.values())
        if total <= 0:
            log.warning(
                f"No valid market cap data at {rebalance_date.date()} — "
                "falling back to equal-weighting."
            )
            return self._equal_weights(tickers)

        weights = {t: mcap[t] / total for t in tickers}

        # Sanity check
        weight_sum = sum(weights.values())
        if abs(weight_sum - 1.0) > 0.01:
            log.warning(f"Weights sum to {weight_sum:.4f}, re-normalising.")
            weights = {t: w / weight_sum for t, w in weights.items()}

        return weights

    def compute_dollar_allocations(
        self,
        weights: Dict[str, float],
        total_capital: float,
        transaction_cost: float = config.TRANSACTION_COST,
    ) -> Dict[str, float]:
        """
        Convert weights to dollar amounts after deducting transaction costs
        on the buy side.

        net_allocated = total_capital × (1 - transaction_cost_per_stock_avg)
        """
        # Transaction cost: paid on each buy
        # Deducted from each position's allocation
        allocations = {}
        for ticker, w in weights.items():
            gross = total_capital * w
            net   = gross * (1.0 - transaction_cost)  # buy-side cost
            allocations[ticker] = net

        return allocations
