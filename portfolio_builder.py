"""
portfolio_builder.py
====================
Ranks S&P 500 stocks by 12-month momentum and builds the portfolio.json
file consumed by stop_loss_monitor.py.

Run once per rebalancing date to:
  1. Download 12 months of S&P 500 price history
  2. Compute geometric 12-month returns (skip most recent month)
  3. Filter by minimum price ($10)
  4. Select top N by momentum
  5. Compute EW or VW weights
  6. Write portfolio.json with entry prices and stop-loss levels

Usage:
    # Build top-10 equal-weighted portfolio (default)
    python portfolio_builder.py

    # Build top-15 value-weighted
    python portfolio_builder.py --top-n 15 --weighting VW

    # Dry run — show selections without saving
    python portfolio_builder.py --dry-run
"""

import os
import json
import argparse
import logging
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
import requests

import config # Import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Strategy parameters ───────────────────────────────────────────────────
LOOKBACK_MONTHS  = 12
SKIP_MONTHS      = 1        # skip most recent month (avoids short-term reversal)
HOLDING_MONTHS   = 12
STOP_LOSS_PCT    = 0.10
MIN_PRICE        = 10.0
TRANSACTION_COST = 0.001    # 0.1% per trade
INITIAL_CAPITAL  = 100_000

SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP500_GITHUB_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes(08-01-2023).csv"
)


# ═══════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════

def robust_asof(series: pd.Series, ts: pd.Timestamp) -> float:
    """
    Safely look up value asof timestamp, handling pandas unit/tz mismatches.
    Helps avoid 'ValueError: Cannot losslessly convert units' in pandas 2.0+.
    """
    # 1. Try exact timestamp
    try:
        return series.asof(ts)
    except ValueError:
        pass
        
    # 2. Try pydatetime (bypasses some strict pandas checks)
    try:
        return series.asof(ts.to_pydatetime())
    except ValueError:
        pass

    # 3. Try string YYYY-MM-DD
    try:
        return series.asof(ts.strftime('%Y-%m-%d'))
    except ValueError:
        return np.nan

# ═══════════════════════════════════════════════════════════════════════════
# Universe Loader
# ═══════════════════════════════════════════════════════════════════════════

def load_sp500_tickers() -> list:
    """
    Load S&P 500 tickers.  Tries GitHub historical source first,
    falls back to Wikipedia current list with a clear warning.
    """
    try:
        log.info("Fetching S&P 500 tickers from Wikipedia …")
        import io
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(SP500_WIKI_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        tickers = [
            str(t).strip().replace(".", "-").upper()
            for t in tables[0]["Symbol"].tolist()
        ]
        log.info(f"  Loaded {len(tickers)} tickers from Wikipedia.")
        log.warning(
            "NOTE: Using current S&P 500 list (survivorship bias present). "
            "For production use, supply a point-in-time constituent database."
        )
        return tickers
    except Exception as e:
        log.error(f"Failed to load tickers: {e}")
        return []


# ═══════════════════════════════════════════════════════════════════════════
# Momentum Ranker
# ═══════════════════════════════════════════════════════════════════════════

class MomentumRanker:
    """
    Downloads prices and ranks stocks by geometric 12-month return
    with a 1-month skip (standard academic implementation).
    """

    def __init__(self, tickers: list, capital: float = INITIAL_CAPITAL):
        self.tickers = tickers
        self.capital = capital

    def get_ranking_dates(self) -> tuple:
        """
        Calculate ranking window end and start.
        Today = rebalancing date (start of holding period).
        Ranking end  = end of month t-2  (skip month t-1)
        Ranking start= end of month t-(lookback+2)
        """
        # Normalize to midnight to avoid precision issues
        today        = pd.Timestamp.today().normalize()
        ranking_end  = today - pd.DateOffset(months=SKIP_MONTHS)
        ranking_end  = ranking_end + pd.offsets.BMonthEnd(0)
        ranking_start= ranking_end - pd.DateOffset(months=LOOKBACK_MONTHS)
        ranking_start= ranking_start + pd.offsets.BMonthEnd(0)
        return ranking_start, ranking_end

    def download_prices(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Download adjusted close prices for all tickers."""
        log.info(f"Downloading prices {start.date()} → {end.date()} for {len(self.tickers)} tickers …")
        batch_size = 100
        frames = []
        for i in range(0, len(self.tickers), batch_size):
            batch = self.tickers[i:i+batch_size]
            try:
                raw = yf.download(
                    batch,
                    start       = start.strftime("%Y-%m-%d"),
                    end         = (end + timedelta(days=5)).strftime("%Y-%m-%d"),
                    auto_adjust = True,
                    progress    = False,
                    group_by    = "column",
                )
                if raw.empty:
                    continue
                if isinstance(raw.columns, pd.MultiIndex):
                    frames.append(raw["Close"])
                else:
                    frames.append(raw[["Close"]].rename(columns={"Close": batch[0]}))
                log.info(f"  Batch {i//batch_size + 1}: {len(batch)} tickers downloaded.")
            except Exception as e:
                log.warning(f"  Batch {i//batch_size + 1} error: {e}")
        if not frames:
            raise RuntimeError("No price data downloaded.")
        prices = pd.concat(frames, axis=1)
        prices = prices.loc[:, ~prices.columns.duplicated()]
        return prices

    def compute_momentum_scores(
        self,
        prices: pd.DataFrame,
        ranking_start: pd.Timestamp,
        ranking_end: pd.Timestamp,
    ) -> pd.Series:
        """
        Compute geometric 12-month return for each stock.
        R = (P_end / P_start) - 1   (geometric, not arithmetic)
        """
        # Normalize timezones
        if not prices.empty:
            idx = prices.index
            if idx.tz is not None:
                if ranking_start.tz is None:
                    ranking_start = ranking_start.tz_localize(idx.tz)
                if ranking_end.tz is None:
                    ranking_end = ranking_end.tz_localize(idx.tz)
            else:
                if ranking_start.tz is not None:
                    ranking_start = ranking_start.tz_localize(None)
                    ranking_end = ranking_end.tz_localize(None)

        scores = {}
        for ticker in prices.columns:
            series = prices[ticker].dropna()
            
            start_px = robust_asof(series, ranking_start)
            end_px   = robust_asof(series, ranking_end)

            if pd.isna(start_px) or pd.isna(end_px) or start_px <= 0:
                continue
            scores[ticker] = (end_px / start_px) - 1.0
        return pd.Series(scores, name="momentum_score").sort_values(ascending=False)

    def select_winners(
        self,
        scores: pd.Series,
        prices: pd.DataFrame,
        ranking_end: pd.Timestamp,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """
        Filter by minimum price and select top N momentum winners.
        Returns a DataFrame with ticker, name, score, price info.
        """
        # Normalize timezone
        if not prices.empty:
            idx = prices.index
            if idx.tz is not None:
                if ranking_end.tz is None:
                    ranking_end = ranking_end.tz_localize(idx.tz)
            else:
                if ranking_end.tz is not None:
                    ranking_end = ranking_end.tz_localize(None)

        eligible = []
        for ticker, score in scores.items():
            price_now = robust_asof(prices[ticker], ranking_end)

            if pd.isna(price_now) or price_now < MIN_PRICE:
                continue
            eligible.append({"ticker": ticker, "momentum_score": score, "price": price_now})

        eligible_df = pd.DataFrame(eligible)
        if eligible_df.empty:
            return pd.DataFrame()

        return eligible_df.head(top_n).reset_index(drop=True)

    def compute_weights(
        self,
        winners: pd.DataFrame,
        prices: pd.DataFrame,
        ranking_end: pd.Timestamp,
        scheme: str = "EW",
    ) -> pd.DataFrame:
        """
        Compute EW or VW portfolio weights.
        VW uses market cap proxy = price (true shares outstanding not available here;
        use a fundamentals database for production-grade VW).
        """
        winners = winners.copy()

        if scheme == "EW":
            n = len(winners)
            winners["weight_pct"] = 100.0 / n

        elif scheme == "VW":
            # Proxy: VW by price (rough approximation; ideally use shares * price)
            # For production: fetch shares_outstanding from yfinance .info
            log.warning(
                "VW mode: using price as market-cap proxy. "
                "For true VW, integrate a fundamentals data source."
            )
            total_price = winners["price"].sum()
            winners["weight_pct"] = (winners["price"] / total_price * 100).round(4)

        else:
            raise ValueError(f"Unknown scheme: {scheme}. Use 'EW' or 'VW'.")

        return winners

    def build_portfolio_json(
        self,
        winners: pd.DataFrame,
        rebalance_date: pd.Timestamp,
        scheme: str,
    ) -> dict:
        """
        Build the portfolio.json dict from winner selection.
        Entry prices use today's opening price (or last close if not available).
        """
        holding_end = rebalance_date + pd.DateOffset(months=HOLDING_MONTHS)

        # Fetch today's open price for each winner (actual entry price)
        tickers_list = winners["ticker"].tolist()
        log.info("Fetching today's open prices for entry prices …")
        try:
            today_data = yf.download(
                tickers_list, period="2d", auto_adjust=True,
                progress=False, group_by="column"
            )
        except Exception:
            today_data = pd.DataFrame()

        positions = []
        for _, row in winners.iterrows():
            ticker = row["ticker"]
            entry_price = float(row["price"])  # fallback

            # Try to get today's actual open
            if not today_data.empty and isinstance(today_data.columns, pd.MultiIndex):
                try:
                    open_px = today_data["Open"][ticker].dropna().iloc[-1]
                    if pd.notna(open_px) and float(open_px) > 0:
                        entry_price = float(open_px)
                except Exception:
                    pass

            # After transaction cost
            allocated_capital = self.capital * row["weight_pct"] / 100
            net_capital       = allocated_capital * (1 - TRANSACTION_COST)
            shares            = net_capital / entry_price
            stop_price        = round(entry_price * (1 - STOP_LOSS_PCT), 4)

            positions.append({
                "ticker":       ticker,
                "name":         ticker,  # add name lookup if desired
                "entry_price":  round(entry_price, 4),
                "entry_date":   rebalance_date.date().isoformat(),
                "shares":       round(shares, 4),
                "weight_pct":   round(float(row["weight_pct"]), 4),
                "momentum_score": round(float(row["momentum_score"]) * 100, 2),
                "status":       "active",
                "stop_price":   stop_price,
                "exit_price":   None,
                "exit_date":    None,
                "exit_reason":  None,
            })

        return {
            "formation_date":    rebalance_date.date().isoformat(),
            "holding_end_date":  holding_end.date().isoformat(),
            "rebalance_months":  HOLDING_MONTHS,
            "lookback_months":   LOOKBACK_MONTHS,
            "weighting_scheme":  scheme,
            "stop_loss_pct":     STOP_LOSS_PCT,
            "initial_capital":   self.capital,
            "num_positions":     len(positions),
            "positions":         positions,
        }


# ═══════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Build momentum portfolio")
    # Removed --top-n argument as it will now iterate through config.TOP_N_LIST
    parser.add_argument("--weighting",type=str, default="EW", choices=["EW","VW"], help="EW or VW")
    parser.add_argument("--capital",  type=float, default=INITIAL_CAPITAL)
    # Removed --output argument as it will be dynamically named
    parser.add_argument("--dry-run",  action="store_true", help="Print selections without saving")
    args = parser.parse_args()

    log.info(f"Building momentum portfolios for TOP_N: {config.TOP_N_LIST} …")

    # 1. Load universe (only once)
    tickers = load_sp500_tickers()
    if not tickers:
        log.error("No tickers loaded — exiting.")
        return

    # 2. Get ranking dates (only once)
    ranker = MomentumRanker(tickers, capital=args.capital)
    start, end = ranker.get_ranking_dates()
    log.info(f"Ranking window: {start.date()} → {end.date()}")

    # 3. Download prices (only once)
    prices  = ranker.download_prices(start, end)
    scores  = ranker.compute_momentum_scores(prices, start, end)

    # Iterate through TOP_N_LIST from config
    for top_n_val in config.TOP_N_LIST:
        log.info(f"\nBuilding top-{top_n_val} {args.weighting} momentum portfolio …")

        winners = ranker.select_winners(scores, prices, end, top_n=top_n_val)
        winners = ranker.compute_weights(winners, prices, end, scheme=args.weighting)

        # 3. Display results
        today = pd.Timestamp.today()
        print(f"\n{'═'*70}")
        print(f"  TOP-{top_n_val} MOMENTUM WINNERS — {today.date()}")
        print(f"  Lookback: {LOOKBACK_MONTHS}M (skip {SKIP_MONTHS}M)  |  "
              f"Weighting: {args.weighting}  |  Stop-Loss: {STOP_LOSS_PCT:.0%}")
        print(f"{'═'*70}")
        print(f"  {'Rank':>4}  {'Ticker':<6}  {'12M Ret':>8}  {'Price':>8}  "
              f"{'Weight':>7}  {'$Alloc':>9}  {'Stop $':>9}")
        print(f"  {'─'*4}  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*7}  {'─'*9}  {'─'*9}")
        for i, row in winners.iterrows():
            alloc = args.capital * row["weight_pct"] / 100
            stop  = row["price"] * (1 - STOP_LOSS_PCT)
            print(f"  {i+1:>4}  {row['ticker']:<6}  "
                  f"{row['momentum_score']:>+7.1%}  "
                  f"${row['price']:>7.2f}  "
                  f"{row['weight_pct']:>6.2f}%  "
                  f"${alloc:>8,.0f}  "
                  f"${stop:>8.2f}")
        print(f"{'═'*70}")

        if args.dry_run:
            log.info(f"Dry run — portfolio_top{top_n_val}.json not written.")
        else:
            # 4. Build and save portfolio.json
            output_filename = f"portfolio_top{top_n_val}.json"
            portfolio = ranker.build_portfolio_json(winners, today, args.weighting)
            with open(output_filename, "w") as f:
                json.dump(portfolio, f, indent=2, default=str)
            log.info(f"\nPortfolio saved to {output_filename}")
            log.info(f"  Run daily:  python stop_loss_monitor.py --portfolio {output_filename}")

    log.info("\nAll requested portfolios built.")
    log.info(f"  To monitor a specific portfolio, run:  python stop_loss_monitor.py --portfolio portfolio_topXX.json")


if __name__ == "__main__":
    main()
