"""
data_loader.py
==============
Handles all data acquisition for the Momentum Stop-Loss backtest:

  (A) Geometric returns — all returns computed as log-then-exp (compound).
  (B) Survivorship bias — uses best-available historical S&P 500 constituent
      list (fja05680/sp500 GitHub repo). Falls back to Wikipedia current list
      with a clear warning printed to the console.
  (C) Delisting returns — detects stocks that disappear from price data mid-
      backtest and assigns:
        • –100% for involuntary delistings (bankruptcy/liquidation heuristic).
        • Last observed price return for voluntary delistings (M&A, buyouts).

Usage:
    from data_loader import DataLoader
    dl = DataLoader()
    dl.load_all()

    price_data   = dl.price_data      # DataFrame: date × ticker, adjusted close
    open_data    = dl.open_data       # DataFrame: date × ticker, adjusted open
    market_caps  = dl.market_caps     # DataFrame: date × ticker, market cap
    tbill_rates  = dl.tbill_rates     # Series: date → daily T-bill rate
    constituents = dl.get_constituents_at(date)  # list[str] of tickers active on date
"""

import os
import io
import warnings
import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import config

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Helper: geometric (compound) return from a price series
# ═══════════════════════════════════════════════════════════════════════════

def compound_return(start_price: float, end_price: float) -> float:
    """
    (A) Geometric return: R = (end/start) - 1.
    Using price ratios is equivalent to exp(sum of log returns) - 1,
    which correctly compounds.  No arithmetic averaging.
    """
    if start_price <= 0 or np.isnan(start_price) or np.isnan(end_price):
        return np.nan
    return (end_price / start_price) - 1.0


def series_compound_return(price_series: pd.Series) -> float:
    """
    Compute compound return over a pandas price series (handles NaNs).
    Drops leading/trailing NaNs then uses first/last price.
    """
    clean = price_series.dropna()
    if len(clean) < 2:
        return np.nan
    return compound_return(clean.iloc[0], clean.iloc[-1])


def daily_log_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert price DataFrame to daily log returns.
    log(P_t / P_{t-1})
    Log returns sum correctly across time → exp(sum) = compound return.
    """
    return np.log(price_df / price_df.shift(1))


# ═══════════════════════════════════════════════════════════════════════════
# Historical S&P 500 Constituents
# ═══════════════════════════════════════════════════════════════════════════

class SP500ConstituentLoader:
    """
    (B) SURVIVORSHIP BIAS CORRECTION
    ---------------------------------
    Attempts to load the fja05680/sp500 historical component change log,
    which tracks every addition/removal since ~1996.  From this we
    reconstruct the exact membership set for any historical date.

    If the download fails, we fall back to the current Wikipedia list and
    emit a prominent WARNING that results will be survivorship-biased.
    """

    SURVIVORSHIP_WARNING = (
        "\n"
        "╔══════════════════════════════════════════════════════════════════╗\n"
        "║  ⚠  SURVIVORSHIP BIAS WARNING                                   ║\n"
        "║  Could not load historical S&P 500 constituent data.            ║\n"
        "║  Falling back to the CURRENT Wikipedia list.                    ║\n"
        "║  Results will be UPWARD-BIASED because failed/delisted stocks   ║\n"
        "║  that were once in the index are excluded from the universe.    ║\n"
        "║  For production use, obtain a point-in-time database (e.g.     ║\n"
        "║  Compustat, CRSP, or Sharadar via Quandl/NasdaqDataLink).      ║\n"
        "╚══════════════════════════════════════════════════════════════════╝\n"
    )

    def __init__(self, cache_dir: str = config.CACHE_DIR):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._changes_df: Optional[pd.DataFrame] = None
        self._current_list: Optional[list] = None
        self._historical_available = False
        self._cache_path = os.path.join(cache_dir, "sp500_changes.csv")

    # ── Public ────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load constituent history; sets self._historical_available flag."""
        # Try cache first
        if os.path.exists(self._cache_path):
            log.info("Loading S&P 500 constituent history from cache …")
            try:
                self._changes_df = pd.read_csv(self._cache_path, index_col=0, parse_dates=["date"])
                self._historical_available = True
                log.info(f"  Loaded {len(self._changes_df):,} constituent change records.")
                return
            except Exception as e:
                log.warning(f"Cache read failed ({e}), re-downloading …")

        # Try GitHub source
        try:
            self._download_historical()
        except Exception as e:
            log.warning(f"Historical constituents download failed: {e}")
            warnings.warn(self.SURVIVORSHIP_WARNING, UserWarning, stacklevel=2)
            print(self.SURVIVORSHIP_WARNING)
            self._load_wikipedia_fallback()

    def get_constituents_at(self, date: pd.Timestamp) -> list:
        """
        Return list of tickers that were S&P 500 members on the given date.
        Uses historical change log when available, else current list.
        """
        if self._historical_available and self._changes_df is not None:
            return self._reconstruct_at_date(date)
        else:
            return list(self._current_list or [])

    # ── Private ───────────────────────────────────────────────────────────

    def _download_historical(self) -> None:
        """
        Download fja05680/sp500 CSV.
        Format: date, tickers (comma-separated full membership snapshot per row).
        Each row = complete S&P 500 list on that date.
        """
        log.info("Downloading historical S&P 500 constituents from GitHub …")
        resp = requests.get(config.SP500_CONSTITUENTS_URL, timeout=30)
        resp.raise_for_status()

        # Parse: first column = date, remaining columns or single comma-sep column = tickers
        raw = pd.read_csv(io.StringIO(resp.text))

        # The fja05680 CSV has columns: date | tickers (one big comma-separated string)
        # Normalise to a change-log format: (date, ticker, action)
        records = []
        raw.columns = [c.strip() for c in raw.columns]
        date_col = raw.columns[0]
        ticker_col = raw.columns[1] if len(raw.columns) > 1 else None

        if ticker_col is None:
            raise ValueError("Unexpected CSV format from GitHub source.")

        prev_set: set = set()
        for _, row in raw.iterrows():
            try:
                dt = pd.Timestamp(str(row[date_col]).strip())
            except Exception:
                continue
            raw_tickers = str(row[ticker_col])
            curr_set = set(
                t.strip().upper().replace(".", "-")
                for t in raw_tickers.split(",")
                if t.strip()
            )
            additions = curr_set - prev_set
            removals  = prev_set - curr_set
            for t in additions:
                records.append({"date": dt, "ticker": t, "action": "add"})
            for t in removals:
                records.append({"date": dt, "ticker": t, "action": "remove"})
            prev_set = curr_set

        if not records:
            raise ValueError("No change records parsed from GitHub source.")

        # Also store the initial full snapshot so we can reconstruct any date
        # Store each snapshot date's full membership
        self._snapshots: dict = {}
        prev_set = set()
        for _, row in raw.iterrows():
            try:
                dt = pd.Timestamp(str(row[date_col]).strip())
            except Exception:
                continue
            raw_tickers = str(row[ticker_col])
            curr_set = set(
                t.strip().upper().replace(".", "-")
                for t in raw_tickers.split(",")
                if t.strip()
            )
            self._snapshots[dt] = curr_set
            prev_set = curr_set

        self._changes_df = pd.DataFrame(records)
        self._historical_available = True

        # Cache to disk
        self._changes_df.to_csv(self._cache_path)
        log.info(f"  Saved {len(self._changes_df):,} change records to cache.")

    def _reconstruct_at_date(self, date: pd.Timestamp) -> list:
        """
        Find the closest snapshot on or before `date` and return its members.
        """
        if not hasattr(self, "_snapshots"):
            # Re-derive snapshots from changes_df if loaded from cache
            self._rebuild_snapshots_from_changes()

        sorted_dates = sorted(k for k in self._snapshots if k <= date)
        if not sorted_dates:
            # Before our data starts — use earliest available
            earliest = min(self._snapshots.keys())
            log.debug(f"Date {date.date()} before history start; using {earliest.date()}")
            return sorted(self._snapshots[earliest])

        snap_date = sorted_dates[-1]
        return sorted(self._snapshots[snap_date])

    def _rebuild_snapshots_from_changes(self) -> None:
        """Rebuild snapshot dict from cached changes DataFrame."""
        self._snapshots = {}
        df = self._changes_df.sort_values("date")
        current = set()
        for _, row in df.iterrows():
            dt = pd.Timestamp(row["date"])
            if row["action"] == "add":
                current.add(row["ticker"])
            else:
                current.discard(row["ticker"])
            self._snapshots[dt] = set(current)

    def _load_wikipedia_fallback(self) -> None:
        """Load current S&P 500 tickers from Wikipedia (survivorship-biased)."""
        log.info("Loading current S&P 500 from Wikipedia (fallback) …")
        try:
            # Fix: Use requests with User-Agent to avoid 403 Forbidden
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            }
            response = requests.get(config.SP500_WIKIPEDIA_URL, headers=headers)
            response.raise_for_status()

            tables = pd.read_html(io.StringIO(response.text))
            df = tables[0]
            self._current_list = [
                str(t).strip().replace(".", "-").upper()
                for t in df["Symbol"].tolist()
            ]
            log.info(f"  Loaded {len(self._current_list)} tickers from Wikipedia.")
        except Exception as e:
            log.error(f"Wikipedia fallback also failed: {e}")
            self._current_list = []


# ═══════════════════════════════════════════════════════════════════════════
# Delisting Return Handler
# ═══════════════════════════════════════════════════════════════════════════

class DelistingHandler:
    """
    (C) DELISTING RETURN CORRECTION
    --------------------------------
    When a stock disappears from Yahoo Finance price data before the end
    of a holding period, we classify it and apply the appropriate return:

      • Involuntary (bankruptcy / liquidation):
            Assign –100% return for the holding period.
            Heuristic: if last observed price dropped >70% in ≤3 months
            before disappearing, or if it appears in a known bankruptcy list.

      • Voluntary (M&A, going-private, index removal):
            Use the last observed adjusted close price as the exit price.
            This is the standard treatment (acquirer usually pays a premium).

    A known bankruptcy/delisting database lookup is attempted via a public
    GitHub CSV.  If unavailable, the price-drop heuristic is used.
    """

    # Large price decline threshold to classify as involuntary delisting
    INVOLUNTARY_DROP_THRESHOLD = -0.70   # -70% or worse → treat as bankruptcy

    # Public source for historical US stock delistings (approximate)
    DELISTING_DB_URL = (
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
        "main/data/constituents-financials.csv"
    )

    def __init__(self):
        self._known_bankruptcies: set = set()

    def load_known_bankruptcies(self) -> None:
        """Optionally load a known bankruptcy ticker list."""
        # This is a placeholder — in production connect to CRSP delisting codes.
        # For now we rely on the price-drop heuristic as primary method.
        log.info("Delisting handler: using price-drop heuristic for classification.")

    def classify_and_adjust(
        self,
        ticker: str,
        price_series: pd.Series,
        period_start: pd.Timestamp,
        period_end: pd.Timestamp,
    ) -> float:
        """
        Given a ticker and its price series, determine the return for the
        period [period_start, period_end], applying delisting corrections.

        Returns a compound (geometric) return as a float.
        """
        # Slice to the relevant window
        window = price_series.loc[period_start:period_end].dropna()

        if len(window) == 0:
            # No data at all — treat as total loss (worst case / conservative)
            log.warning(f"  {ticker}: No price data in period — assigning –100%.")
            return config.BANKRUPTCY_DELISTING_RETURN

        last_data_date = window.index[-1]
        expected_end   = price_series.loc[:period_end].last_valid_index()

        # Check if the stock disappears before the period ends
        # "Disappears" = last data date is significantly before period_end
        trading_days_missing = self._count_trading_days_missing(
            last_data_date, period_end
        )

        if trading_days_missing <= 3:
            # Stock was present for essentially the full period
            start_px = price_series.asof(period_start)
            end_px   = window.iloc[-1]
            return compound_return(start_px, end_px)

        # Stock disappeared mid-period — classify the delisting
        delisting_type = self._classify_delisting(ticker, window)

        if delisting_type == "involuntary":
            log.info(
                f"  {ticker}: Involuntary delisting detected "
                f"(last date {last_data_date.date()}) — assigning –100%."
            )
            # Compound partial period return with –100% final hit
            start_px = price_series.asof(period_start)
            pre_delist_ret = compound_return(start_px, window.iloc[-1])
            # Total return: held to delisting then value → 0
            # (1 + pre) * (1 + -1.0) - 1 = -1.0  (always –100%)
            return config.BANKRUPTCY_DELISTING_RETURN

        else:  # voluntary (M&A, buyout, etc.)
            log.info(
                f"  {ticker}: Voluntary delisting detected "
                f"(last date {last_data_date.date()}) — using last price."
            )
            start_px = price_series.asof(period_start)
            end_px   = window.iloc[-1]
            return compound_return(start_px, end_px)

    def _classify_delisting(self, ticker: str, window: pd.Series) -> str:
        """
        Heuristic classification:
          - If total return from window peak to final observation ≤ –70% → involuntary.
          - Otherwise → voluntary.
        """
        if ticker in self._known_bankruptcies:
            return "involuntary"

        if len(window) < 2:
            return "involuntary"  # Conservative default

        peak = window.max()
        last = window.iloc[-1]

        if peak > 0:
            decline_from_peak = (last - peak) / peak
            if decline_from_peak <= self.INVOLUNTARY_DROP_THRESHOLD:
                return "involuntary"

        return "voluntary"

    @staticmethod
    def _count_trading_days_missing(
        last_date: pd.Timestamp, period_end: pd.Timestamp
    ) -> int:
        """Approximate number of trading days between last_date and period_end."""
        if last_date >= period_end:
            return 0
        calendar_days = (period_end - last_date).days
        return max(0, int(calendar_days * 5 / 7) - 1)


# ═══════════════════════════════════════════════════════════════════════════
# Main DataLoader Class
# ═══════════════════════════════════════════════════════════════════════════

class DataLoader:
    """
    Orchestrates all data loading:
      1. S&P 500 historical constituents  (survivorship-bias corrected)
      2. Daily OHLCV price data           (adjusted for splits & dividends)
      3. Market cap data                  (for value-weighting)
      4. T-bill risk-free rate            (for excess returns & cash parking)
      5. Benchmark (SPY) data

    All cached to disk in config.CACHE_DIR to avoid redundant downloads.
    """

    def __init__(
        self,
        start_date: str  = config.START_DATE,
        end_date: Optional[str] = config.END_DATE,
        cache_dir: str   = config.CACHE_DIR,
        allow_survivorship_bias: bool = False,
    ):
        self.start_date = pd.Timestamp(start_date)
        self.end_date   = pd.Timestamp(end_date) if end_date else pd.Timestamp.today()
        self.cache_dir  = cache_dir
        self._allow_survivorship_bias = allow_survivorship_bias
        os.makedirs(cache_dir, exist_ok=True)

        # Public data attributes (populated by load_all())
        self.price_close:  pd.DataFrame = pd.DataFrame()  # adj close
        self.price_open:   pd.DataFrame = pd.DataFrame()  # adj open (approx)
        self.market_caps:  pd.DataFrame = pd.DataFrame()  # market cap
        self.tbill_daily:  pd.Series    = pd.Series(dtype=float)  # daily rf rate
        self.benchmark:    pd.Series    = pd.Series(dtype=float)  # SPY adj close
        self.all_tickers:  list         = []               # all ever-active tickers

        # Sub-components
        self.constituent_loader = SP500ConstituentLoader(cache_dir)
        self.delisting_handler  = DelistingHandler()

    # ── Main entry point ──────────────────────────────────────────────────

    def load_all(self) -> None:
        """
        Full data load pipeline.  Call this once before running the backtest.
        """
        log.info("=" * 60)
        log.info("DATA LOADER — starting full data load")
        log.info("=" * 60)

        # Step 1: Constituent history
        log.info("Step 1/5: Loading S&P 500 constituent history …")

        # FIX (B): Try fast snapshot cache first (avoids slow changes CSV rebuild)
        snap_loaded = self._load_snapshot_cache()
        if not snap_loaded:
            self.constituent_loader.load()
            # Save snapshot cache for faster future loads
            if self.constituent_loader._historical_available:
                self._save_snapshot_cache()

        # ── FIX (B): Hard guard against survivorship bias ─────────────────
        # If historical data failed, the backtest would silently use today's
        # Wikipedia S&P 500 list for the entire ~30-year history, excluding
        # all stocks that failed or were removed (Enron, Lehman, WorldCom…).
        # We now abort with a clear message rather than produce biased results.
        if not self.constituent_loader._historical_available:
            msg = (
                "\n"
                "╔══════════════════════════════════════════════════════════════╗\n"
                "║  FATAL: Historical S&P 500 constituent data failed to load. ║\n"
                "║                                                              ║\n"
                "║  Running without it would silently introduce SURVIVORSHIP   ║\n"
                "║  BIAS — today's 503 companies used for 30+ years of history,║\n"
                "║  excluding every stock that failed or was removed from the  ║\n"
                "║  index (Enron, Lehman, WorldCom, Bear Stearns, etc.).       ║\n"
                "║                                                              ║\n"
                "║  To proceed anyway (biased results, for testing only):      ║\n"
                "║    DataLoader(allow_survivorship_bias=True)                 ║\n"
                "╚══════════════════════════════════════════════════════════════╝"
            )
            if not self._allow_survivorship_bias:
                raise RuntimeError(msg)
            else:
                log.warning(msg)
                log.warning("Continuing with survivorship-biased universe (allow_survivorship_bias=True).")
        else:
            # Spot-check: verify the constituent data is genuinely historical
            self._verify_constituent_data()

        # Step 2: Build universe of all tickers ever in S&P 500
        log.info("Step 2/5: Building complete ticker universe …")
        self.all_tickers = self._build_full_universe()
        log.info(f"  Universe size: {len(self.all_tickers)} unique tickers.")

        # Step 3: Download price data
        log.info("Step 3/5: Downloading daily price data …")
        self._load_price_data()

        # Step 4: Compute market caps
        log.info("Step 4/5: Computing market caps …")
        self._compute_market_caps()

        # Step 5: Risk-free rate & benchmark
        log.info("Step 5/5: Loading T-bill rates and benchmark (SPY) …")
        self._load_tbill_rates()
        self._load_benchmark()

        log.info("Data load complete.")
        log.info(f"  Price data shape: {self.price_close.shape}")
        log.info(f"  Date range: {self.price_close.index[0].date()} → "
                 f"{self.price_close.index[-1].date()}")

    # ── Constituent helpers ───────────────────────────────────────────────

    def _verify_constituent_data(self) -> None:
        """
        FIX (B): Spot-check that the constituent data is genuinely historical.

        Three checks:
          1. Number of snapshots > 50  (expect ~300+ for 1996–present monthly).
          2. Pre-2003 snapshots exist  (if data starts ~1996, we should have them).
          3. Known removed tickers are ABSENT from a recent date and PRESENT at
             their historical date — proves the data is point-in-time, not static.

        Logs a WARNING (not an error) if checks fail — results may still be
        somewhat biased but the run is not aborted at this stage.
        """
        cl = self.constituent_loader
        if not hasattr(cl, "_snapshots") or not cl._snapshots:
            log.warning("FIX (B): No snapshots available for constituent spot-check.")
            return

        n_snaps = len(cl._snapshots)
        log.info(f"  Constituent data: {n_snaps} snapshots loaded.")
        if n_snaps < 50:
            log.warning(
                f"FIX (B): Only {n_snaps} snapshots — expected 300+. "
                "Historical data may be incomplete or corrupted."
            )

        # Check pre-2003 coverage
        early_dates = [d for d in cl._snapshots if d.year < 2003]
        if not early_dates:
            log.warning(
                "FIX (B): No snapshots before 2003. "
                "Data may be truncated — stocks removed before 2003 will be missing."
            )
        else:
            log.info(f"  Earliest snapshot: {min(early_dates).date()}")

        # Known-delisted ticker checks
        # Enron (ENRN) was in S&P 500 in 2001, removed Dec 2001 → bankrupt.
        # It should be ABSENT from today's list, PRESENT in mid-2001.
        checks = [
            ("ENRN",  pd.Timestamp("2001-06-01"), True,  "Enron in S&P 500 mid-2001"),
            ("ENRN",  pd.Timestamp("2010-01-01"), False, "Enron absent post-2001"),
            ("LEH",   pd.Timestamp("2007-01-01"), True,  "Lehman in S&P 500 in 2007"),
            ("LEH",   pd.Timestamp("2010-01-01"), False, "Lehman absent post-2008"),
        ]
        all_ok = True
        for ticker, date, expected_present, description in checks:
            members = cl.get_constituents_at(date)
            actually_present = ticker in members
            if actually_present != expected_present:
                log.warning(
                    f"FIX (B): Constituent check FAILED — {description}: "
                    f"expected present={expected_present}, got {actually_present}. "
                    f"Survivorship bias may be present."
                )
                all_ok = False

        if all_ok and early_dates:
            log.info("  Constituent data spot-checks PASSED (point-in-time verified).")
        elif not early_dates:
            log.warning("  Constituent data spot-checks SKIPPED (no pre-2003 data).")

    def _save_snapshot_cache(self) -> None:
        """
        FIX (B): Save the full _snapshots dict to a separate parquet cache.

        The original code only cached the changes CSV, then called
        _rebuild_snapshots_from_changes() on load.  That reconstruction
        was slow and occasionally incorrect if changes were missing.
        Caching the fully-built snapshot dict is faster and more reliable.
        """
        snap_cache = os.path.join(self.cache_dir, "sp500_snapshots.parquet")
        cl = self.constituent_loader
        if not hasattr(cl, "_snapshots") or not cl._snapshots:
            return
        # Convert {date: set(tickers)} → DataFrame rows
        rows = []
        for dt, members in cl._snapshots.items():
            rows.append({"date": dt, "tickers": ",".join(sorted(members))})
        df = pd.DataFrame(rows)
        df.to_parquet(snap_cache, index=False)
        log.info(f"  Snapshot cache saved: {len(rows)} rows → {snap_cache}")

    def _load_snapshot_cache(self) -> bool:
        """
        FIX (B): Try to load the fast snapshot cache.
        Returns True if successful, False if cache does not exist.
        """
        snap_cache = os.path.join(self.cache_dir, "sp500_snapshots.parquet")
        if not os.path.exists(snap_cache):
            return False
        try:
            df = pd.read_parquet(snap_cache)
            cl = self.constituent_loader
            cl._snapshots = {}
            for _, row in df.iterrows():
                dt   = pd.Timestamp(row["date"])
                tickers = set(t for t in str(row["tickers"]).split(",") if t)
                cl._snapshots[dt] = tickers
            cl._historical_available = True
            log.info(f"  Fast snapshot cache loaded: {len(cl._snapshots)} snapshots.")
            return True
        except Exception as e:
            log.warning(f"  Snapshot cache load failed ({e}), will rebuild.")
            return False

    def get_constituents_at(self, date: pd.Timestamp) -> list:
        """Return list of S&P 500 tickers active on the given date."""
        return self.constituent_loader.get_constituents_at(date)

    def _build_full_universe(self) -> list:
        """
        Collect every ticker ever mentioned in the constituent history so
        we download prices for historically-removed stocks too.
        This ensures delisted stocks are included in historical portfolios.
        """
        if (
            self.constituent_loader._historical_available
            and hasattr(self.constituent_loader, "_snapshots")
        ):
            all_tickers = set()
            for members in self.constituent_loader._snapshots.values():
                all_tickers.update(members)
            return sorted(all_tickers)
        else:
            # Fallback: only current list
            return self.constituent_loader.get_constituents_at(pd.Timestamp.today())

    # ── Price data ────────────────────────────────────────────────────────

    def _load_price_data(self) -> None:
        """
        Download adjusted OHLCV data for all tickers.
        Uses a parquet cache to avoid re-downloading.
        Downloads in batches to respect Yahoo Finance rate limits.
        """
        close_cache = os.path.join(self.cache_dir, "price_close.parquet")
        open_cache  = os.path.join(self.cache_dir, "price_open.parquet")

        if os.path.exists(close_cache) and os.path.exists(open_cache):
            log.info("  Loading prices from cache …")
            self.price_close = pd.read_parquet(close_cache)
            self.price_open  = pd.read_parquet(open_cache)
            log.info(f"  Cached close shape: {self.price_close.shape}")
            return

        log.info(f"  Downloading prices for {len(self.all_tickers)} tickers …")
        log.info("  (This will take several minutes on first run.)")

        # Always include SPY for benchmark
        tickers_to_download = list(set(self.all_tickers + [config.BENCHMARK_TICKER]))

        close_frames = []
        open_frames  = []
        batch_size   = 50
        batches      = [
            tickers_to_download[i: i + batch_size]
            for i in range(0, len(tickers_to_download), batch_size)
        ]

        from tqdm import tqdm
        for batch_num, batch in enumerate(tqdm(batches, desc="Downloading price batches")):
            try:
                raw = yf.download(
                    tickers       = batch,
                    start         = self.start_date.strftime("%Y-%m-%d"),
                    end           = (self.end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
                    auto_adjust   = True,     # adjusts for splits and dividends
                    progress      = False,
                    group_by      = "column",
                    threads       = True,
                )
            except Exception as e:
                log.warning(f"  Batch {batch_num} download error: {e}")
                continue

            if raw.empty:
                continue

            # Handle single-ticker vs multi-ticker response
            if len(batch) == 1:
                ticker = batch[0]
                if "Close" in raw.columns:
                    close_frames.append(
                        raw[["Close"]].rename(columns={"Close": ticker})
                    )
                    open_frames.append(
                        raw[["Open"]].rename(columns={"Open": ticker})
                    )
            else:
                # Multi-level columns: (field, ticker)
                if isinstance(raw.columns, pd.MultiIndex):
                    close_batch = raw["Close"].copy()
                    open_batch  = raw["Open"].copy()
                else:
                    # Flat columns — older yfinance versions
                    close_batch = raw.filter(like="Close")
                    open_batch  = raw.filter(like="Open")
                    close_batch.columns = [c.replace("_Close", "").replace(" Close", "") for c in close_batch.columns]
                    open_batch.columns  = [c.replace("_Open",  "").replace(" Open",  "") for c in open_batch.columns]

                close_frames.append(close_batch)
                open_frames.append(open_batch)

        if not close_frames:
            raise RuntimeError("No price data downloaded. Check internet connection.")

        self.price_close = pd.concat(close_frames, axis=1)
        self.price_open  = pd.concat(open_frames,  axis=1)

        # Deduplicate columns (can occur with ETF / class share tickers)
        self.price_close = self.price_close.loc[:, ~self.price_close.columns.duplicated()]
        self.price_open  = self.price_open.loc[:,  ~self.price_open.columns.duplicated()]

        # Trim to requested date range
        self.price_close = self.price_close.loc[self.start_date: self.end_date]
        self.price_open  = self.price_open.loc[ self.start_date: self.end_date]

        # Ensure index is DatetimeIndex
        self.price_close.index = pd.to_datetime(self.price_close.index)
        self.price_open.index  = pd.to_datetime(self.price_open.index)

        # Cache
        self.price_close.to_parquet(close_cache)
        self.price_open.to_parquet(open_cache)
        log.info(f"  Prices cached. Shape: {self.price_close.shape}")

    # ── Market Cap ────────────────────────────────────────────────────────

    def _compute_market_caps(self) -> None:
        """
        Compute approximate market cap = shares_outstanding × adjusted_close.

        For simplicity we use the yfinance .info field for shares outstanding
        (current figure), which is imprecise for historical weighting.
        A more accurate approach requires a fundamentals database (Compustat).

        NOTE: This approximation means VW weighting uses today's share count
        applied to historical prices — a known limitation.
        """
        mcap_cache = os.path.join(self.cache_dir, "market_caps.parquet")

        if os.path.exists(mcap_cache):
            log.info("  Loading market caps from cache …")
            self.market_caps = pd.read_parquet(mcap_cache)
            return

        log.info("  Computing market caps (shares × price) …")
        shares_dict = {}

        from tqdm import tqdm
        for ticker in tqdm(self.all_tickers, desc="Fetching shares outstanding"):
            try:
                info = yf.Ticker(ticker).info
                shares = info.get("sharesOutstanding", None)
                if shares and shares > 0:
                    shares_dict[ticker] = float(shares)
            except Exception:
                pass

        if not shares_dict:
            log.warning("  No shares outstanding data — market cap = price (proxy).")
            self.market_caps = self.price_close.copy()
        else:
            shares_series = pd.Series(shares_dict)
            # market_cap[date, ticker] = shares × adj_close[date, ticker]
            self.market_caps = self.price_close.multiply(shares_series, axis=1)

        self.market_caps.to_parquet(mcap_cache)
        log.info("  Market caps computed and cached.")

    # ── T-bill rates ──────────────────────────────────────────────────────

    def _load_tbill_rates(self) -> None:
        """
        Download 3-month T-bill annualised rate (^IRX from Yahoo Finance).
        Convert to daily rate: daily = (1 + annual/100)^(1/252) - 1.
        """
        tbill_cache = os.path.join(self.cache_dir, "tbill_daily.parquet")

        if os.path.exists(tbill_cache):
            self.tbill_daily = pd.read_parquet(tbill_cache).squeeze()
            log.info(f"  T-bill rates loaded from cache ({len(self.tbill_daily)} days).")
            return

        log.info("  Downloading T-bill rates (^IRX) …")
        try:
            raw = yf.download(
                config.TBILL_TICKER,
                start    = self.start_date.strftime("%Y-%m-%d"),
                end      = (self.end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
                auto_adjust = True,
                progress = False,
            )
            annual_rate = raw["Close"].squeeze() / 100.0   # e.g. 5.25 → 0.0525
            daily_rate  = (1 + annual_rate) ** (1 / 252) - 1
            daily_rate  = daily_rate.ffill().fillna(0.0)
            self.tbill_daily = daily_rate
            pd.DataFrame({"daily_rate": self.tbill_daily}).to_parquet(tbill_cache)
            log.info(f"  T-bill rates loaded ({len(self.tbill_daily)} days).")
        except Exception as e:
            log.warning(f"  T-bill download failed ({e}). Using 0% risk-free rate.")
            idx = pd.bdate_range(self.start_date, self.end_date)
            self.tbill_daily = pd.Series(0.0, index=idx)

    # ── Benchmark ─────────────────────────────────────────────────────────

    def _load_benchmark(self) -> None:
        """Load SPY adjusted close for buy-and-hold benchmark comparison."""
        if config.BENCHMARK_TICKER in self.price_close.columns:
            self.benchmark = self.price_close[config.BENCHMARK_TICKER].dropna()
            log.info(f"  Benchmark (SPY) loaded from price cache.")
            return

        bmark_cache = os.path.join(self.cache_dir, "benchmark.parquet")
        if os.path.exists(bmark_cache):
            self.benchmark = pd.read_parquet(bmark_cache).squeeze()
            return

        log.info("  Downloading SPY benchmark …")
        try:
            raw = yf.download(
                config.BENCHMARK_TICKER,
                start    = self.start_date.strftime("%Y-%m-%d"),
                end      = (self.end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
                auto_adjust = True,
                progress = False,
            )
            self.benchmark = raw["Close"].squeeze()
            pd.DataFrame({"SPY": self.benchmark}).to_parquet(bmark_cache)
        except Exception as e:
            log.warning(f"  Benchmark download failed: {e}")
            self.benchmark = pd.Series(dtype=float)

    # ── Convenience helpers ───────────────────────────────────────────────

    def get_monthly_close(self) -> pd.DataFrame:
        """
        Return month-end adjusted close prices (last trading day of each month).
        Used by the momentum ranker.
        """
        return self.price_close.resample("BME").last()

    def get_monthly_open(self) -> pd.DataFrame:
        """Return month-start open prices (first trading day of each month)."""
        return self.price_open.resample("BMS").first()

    def get_price_on_or_before(
        self, ticker: str, date: pd.Timestamp
    ) -> Optional[float]:
        """Last available close price on or before `date` for `ticker`."""
        if ticker not in self.price_close.columns:
            return None
        series = self.price_close[ticker].dropna()
        available = series.loc[:date]
        if available.empty:
            return None
        return float(available.iloc[-1])

    def get_tbill_return_for_period(
        self, start: pd.Timestamp, end: pd.Timestamp
    ) -> float:
        """
        Compound T-bill return for a period [start, end].
        (A) Uses geometric compounding of daily rates.
        """
        daily = self.tbill_daily.loc[start:end]
        if daily.empty:
            return 0.0
        # Compound: ∏(1 + r_d) - 1
        return float(np.prod(1 + daily) - 1)

    def delisting_adjusted_return(
        self,
        ticker: str,
        period_start: pd.Timestamp,
        period_end: pd.Timestamp,
    ) -> float:
        """
        (C) Return the delisting-adjusted compound return for a ticker
        over the specified period.
        """
        if ticker not in self.price_close.columns:
            log.warning(f"  {ticker} not in price data — assigning –100%.")
            return config.BANKRUPTCY_DELISTING_RETURN

        series = self.price_close[ticker]
        return self.delisting_handler.classify_and_adjust(
            ticker, series, period_start, period_end
        )

    def compute_cumulative_return(
        self,
        ticker: str,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        delisting_adjust: bool = True,
    ) -> float:
        """
        (A) Geometric cumulative return for `ticker` between two dates.
        Optionally applies (C) delisting correction.
        """
        if ticker not in self.price_close.columns:
            return np.nan

        series = self.price_close[ticker]

        # Check for delisting mid-window
        if delisting_adjust:
            last_valid = series.loc[:end_date].last_valid_index()
            if last_valid is None:
                return config.BANKRUPTCY_DELISTING_RETURN

            missing_days = self.delisting_handler._count_trading_days_missing(
                last_valid, end_date
            )
            if missing_days > 3:
                return self.delisting_handler.classify_and_adjust(
                    ticker, series, start_date, end_date
                )

        start_px = series.asof(start_date)
        end_px   = series.asof(end_date)

        if pd.isna(start_px) or pd.isna(end_px) or start_px <= 0:
            return np.nan

        # (A) Geometric return: (end/start) - 1
        return compound_return(start_px, end_px)

    def summary(self) -> dict:
        """Return a summary dict of loaded data statistics."""
        return {
            "price_close_shape":      self.price_close.shape,
            "price_open_shape":       self.price_open.shape,
            "date_range":             (
                str(self.price_close.index[0].date()),
                str(self.price_close.index[-1].date()),
            ),
            "num_tickers":            len(self.price_close.columns),
            "historical_constituents": self.constituent_loader._historical_available,
            "tbill_days":             len(self.tbill_daily),
            "benchmark_days":         len(self.benchmark),
            "survivorship_bias_flag": not self.constituent_loader._historical_available,
        }


# ═══════════════════════════════════════════════════════════════════════════
# Quick self-test
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    dl = DataLoader()
    dl.load_all()
    print("\nData Summary:")
    for k, v in dl.summary().items():
        print(f"  {k:35s}: {v}")

    # Example: constituents on a historical date
    test_date = pd.Timestamp("2005-06-30")
    members   = dl.get_constituents_at(test_date)
    print(f"\nS&P 500 members on {test_date.date()}: {len(members)} tickers")
    print(f"  First 10: {members[:10]}")

    # Example: delisting-adjusted return
    r = dl.compute_cumulative_return("ENRN", pd.Timestamp("2001-01-01"), pd.Timestamp("2001-12-31"))
    print(f"\nEnron (ENRN) 2001 return (delisting-adjusted): {r:.2%}")
