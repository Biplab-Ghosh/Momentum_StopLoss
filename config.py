"""
config.py
=========
Central configuration for the Momentum Stop-Loss Strategy backtest.
Based on Han, Zhou & Zhu (2014) "Taming Momentum Crashes".
"""

# ── Backtest Period ─────────────────────────────────────────────────────────
START_DATE = "1993-01-01"   # Yahoo Finance reliable data starts ~1993
END_DATE   = None           # None = latest available

# ── Universe & Filters ───────────────────────────────────────────────────────
MIN_STOCK_PRICE    = 10.0   # Exclude stocks priced below $10 at ranking date
SKIP_MONTH         = 1      # Skip 1 month before holding period (t-2 convention)

# ── Stop-Loss ────────────────────────────────────────────────────────────────
STOP_LOSS_LEVEL    = 0.10   # 10% stop-loss threshold (primary result in paper)

# ── Transaction Costs ────────────────────────────────────────────────────────
TRANSACTION_COST   = 0.001  # 0.1% per trade (one-way)

# ── Capital ──────────────────────────────────────────────────────────────────
INITIAL_CAPITAL    = 100_000.0

# ── Strategy Variants ────────────────────────────────────────────────────────
# 3 sizes × 2 lookbacks × 2 weightings × 4 rebalancing = 48 variants total
TOP_N_LIST = [15, 30, 50]  # Portfolio sizes to implement

LOOKBACK_MONTHS = {
    "6M":  6,    # Cumulative return from t-7 to t-2 (skip most recent month)
    "12M": 12,   # Cumulative return from t-13 to t-2
}

REBALANCE_MONTHS = {
    "3M":  3,
    "6M":  6,
    "9M":  9,
    "12M": 12,
}

WEIGHTING_SCHEMES = ["EW", "VW"]   # Equal-weighted, Value-weighted

# ── Return Methodology ───────────────────────────────────────────────────────
# (A) All portfolio returns use GEOMETRIC (compound) returns.
# Log returns are used internally; exp() to recover compound returns.
USE_GEOMETRIC_RETURNS = True

# ── Delisting Return Rules ───────────────────────────────────────────────────
# (C) Assign -100% to confirmed bankruptcy / involuntary delistings.
# Voluntary delistings (M&A, going private) use last available price.
BANKRUPTCY_DELISTING_RETURN = -1.00   # -100%
# CRSP delisting codes 500-584 = bankruptcy/liquidation (approximated below)
INVOLUNTARY_DELISTING_CODES = {"bankruptcy", "liquidation", "suspension"}

# ── Data Caching ─────────────────────────────────────────────────────────────
CACHE_DIR          = "data_cache"
PRICE_CACHE_FILE   = "price_data.parquet"
CONSTITUENT_CACHE  = "sp500_constituents.csv"

# ── Output ───────────────────────────────────────────────────────────────────
RESULTS_DIR        = "results"
ROLLING_WINDOW     = 12      # months for rolling Sharpe

# ── Risk-Free Rate ───────────────────────────────────────────────────────────
TBILL_TICKER       = "^IRX"  # 3-month T-bill annualised rate (Yahoo Finance)
TRADING_DAYS_YEAR  = 252

# ── Benchmark ────────────────────────────────────────────────────────────────
BENCHMARK_TICKER   = "SPY"

# ── Historical S&P 500 Constituents Source ───────────────────────────────────
# (B) Best free source for point-in-time historical constituents:
#     GitHub: fja05680/sp500  — tracks additions/deletions since ~1996.
#     We download this CSV and reconstruct the active list for any given date.
SP500_CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes(05-20-2024).csv"
)
# Fallback: Wikipedia current list (survivorship-biased — clearly flagged)
SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
