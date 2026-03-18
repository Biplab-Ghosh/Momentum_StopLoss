# Momentum + Stop-Loss Strategy
**Based on:** Han, Zhou & Zhu (2014) — *"Taming Momentum Crashes: A Simple Stop-Loss Strategy"*

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full backtest (downloads data on first run, ~10-20 min)
python main.py

# 3. Force re-download all data
python main.py --nocache

# 4. Custom date range
python main.py --start 2000-01-01 --end 2024-12-31
```

---

## Strategy Summary

| Parameter | Value |
|---|---|
| Universe | S&P 500 (historical point-in-time constituents) |
| Top N stocks | 10 winners |
| Stop-loss level | 10% |
| Lookback periods | 6-month, 12-month |
| Weighting schemes | Equal-weighted (EW), Value-weighted (VW) |
| Rebalancing frequencies | 3M, 6M, 9M, 12M |
| **Total variants** | **16** |
| Transaction costs | 0.1% per trade |
| Initial capital | $100,000 |

---

## Key Design Choices

### (A) Geometric Returns
All returns use geometric (compound) compounding:
- `R = (P_end / P_start) - 1`
- Portfolio returns: weighted sum of geometric position returns
- CAGR: `(∏(1+r_i))^(12/n) - 1`

### (B) Survivorship Bias Correction
Uses the **fja05680/sp500** GitHub dataset which tracks every S&P 500 addition and removal since ~1996. This reconstructs the point-in-time membership for any historical date.

> **Limitation**: If the GitHub data is unavailable, falls back to the current Wikipedia list (upward-biased). A clear warning is printed.

### (C) Delisting Return Correction
- **Involuntary delistings** (bankruptcy/liquidation): Assign **–100%** return.
  - Detected by: price decline >70% from peak before disappearing from Yahoo data.
- **Voluntary delistings** (M&A, buyout): Use last observed adjusted close price.

---

## Stop-Loss Logic (from the paper)

Let `P0` = adjusted close on portfolio formation date.

| Case | Condition | Action |
|---|---|---|
| 1 | `R_open > -10%` AND `R_close > -10%` | Hold, check next day |
| 2 | `R_open > -10%` AND `R_close ≤ -10%` | Sell at exactly `P0 × 0.90` |
| 3 | `R_open ≤ -10%` | Sell at open price (may exceed -10% loss) |

After trigger: proceeds park in T-bill for remainder of holding period.

---

## Output Files

All outputs saved to `results/`:

| File | Description |
|---|---|
| `results_summary.csv` | All metrics for 16 variants + SPY benchmark |
| `equity_curves.png` | Equity curves comparison |
| `drawdown_chart.png` | Rolling drawdown |
| `rolling_sharpe.png` | 12-month rolling Sharpe ratio |
| `heatmap_*.png` | Monthly returns calendar heatmaps |
| `stoploss_frequency.png` | Stop-loss trigger frequency over time |
| `returns_*.csv` | Per-variant monthly return series |
| `backtest.log` | Full execution log |

---

## Project Structure

```
momentum_stoploss/
├── config.py              # All parameters
├── data_loader.py         # Data download + survivorship/delisting corrections
├── universe.py            # Stock eligibility filtering at each ranking date
├── momentum_ranker.py     # Cumulative return ranking, winner selection
├── portfolio.py           # EW and VW weight computation
├── stop_loss.py           # Daily 3-case stop-loss monitoring
├── backtester.py          # Master backtest loop (all 16 variants)
├── performance.py         # All performance metrics (geometric)
├── visualizations.py      # All 6 chart types
├── main.py                # Entry point
├── requirements.txt
└── results/               # Auto-created output directory
```

---

## Notes & Limitations

1. **Data starts ~1993**: Yahoo Finance reliable daily data begins around 1993.
2. **Open price proxy**: Yahoo Finance does not provide true historical open prices adjusted for splits — the `Open` column is used as-is with `auto_adjust=True`.
3. **Market cap approximation**: VW weighting uses current shares outstanding × historical price. True historical float requires a fundamentals database (Compustat/CRSP).
4. **First run time**: Downloading ~500 tickers × 30 years of daily data takes 10-20 minutes. Subsequent runs use the parquet cache (seconds).
