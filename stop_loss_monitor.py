"""
stop_loss_monitor.py
====================
Automated daily stop-loss monitor for individual investors.

Implements the Han, Zhou & Zhu (2014) 3-case stop-loss rule for a
real portfolio of momentum stocks.  Designed to run once per day
(before market open or after close) via a scheduler (cron / Task Scheduler).

Features:
  • Loads portfolio from a JSON file (easy to edit manually)
  • Downloads today's open/close prices via yfinance
  • Applies the exact 3-case stop-loss logic from the paper
  • Sends email alerts for triggered positions
  • Logs every check to a CSV audit trail
  • Completely non-commercial: uses only free data sources

Usage:
    # Run once manually:
    python stop_loss_monitor.py

    # Monitor a specific portfolio:
    python stop_loss_monitor.py --portfolio portfolio_top30.json

    # Schedule daily at 4:30 PM ET (after market close):
    # Linux/Mac:
    #   crontab -e → add:  30 16 * * 1-5 python /path/to/stop_loss_monitor.py
    # Windows Task Scheduler: run daily at 16:30 on weekdays

    # Check status without alerts:
    python stop_loss_monitor.py --status

Configuration:
    Edit PORTFOLIO_FILE to point to your portfolio JSON.
    Edit EMAIL_CONFIG for alert settings (or disable alerts).
"""

import os
import json
import csv
import smtplib
import logging
import argparse
import sys
from datetime import datetime, date
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

# ── Configuration ─────────────────────────────────────────────────────────

PORTFOLIO_FILE = "portfolio_top15.json"   # Default portfolio file
AUDIT_LOG_FILE = "stoploss_audit.csv"
STOP_LOSS_PCT  = 0.10               # 10% stop-loss (matches Han et al. 2014)

# Email alert configuration (set to None to disable)
EMAIL_CONFIG = {
    "enabled":   False,             # Set True to enable email alerts
    "sender":    "your_email@gmail.com",
    "password":  "your_app_password",  # Use Gmail App Password (not login password)
    "recipient": "your_email@gmail.com",
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
}

# ── Logging ───────────────────────────────────────────────────────────────
# Fix: Ensure UTF-8 output if possible, otherwise avoid non-ASCII
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("stoploss_monitor.log", encoding="utf-8"),
    ]
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Portfolio file format (portfolio.json example)
# ═══════════════════════════════════════════════════════════════════════════
"""
{
  "formation_date": "2024-01-02",
  "holding_end_date": "2025-01-02",
  "stop_loss_pct": 0.10,
  "positions": [
    {
      "ticker":        "NVDA",
      "name":          "NVIDIA Corp",
      "entry_price":   495.00,
      "entry_date":    "2024-01-02",
      "shares":        20.20,
      "weight_pct":    10.0,
      "status":        "active",
      "stop_price":    445.50,
      "exit_price":    null,
      "exit_date":     null,
      "exit_reason":   null
    },
    ...
  ]
}
"""


# ═══════════════════════════════════════════════════════════════════════════
# Portfolio Manager
# ═══════════════════════════════════════════════════════════════════════════

class PortfolioManager:
    """Load, save, and update the portfolio JSON file."""

    def __init__(self, filepath: str = PORTFOLIO_FILE):
        self.filepath = filepath

    def load(self) -> dict:
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(
                f"Portfolio file not found: {self.filepath}\n"
                f"Create it using the template in the script docstring, "
                f"or run:  python portfolio_builder.py"
            )
        with open(self.filepath, "r") as f:
            portfolio = json.load(f)
        log.info(f"Loaded portfolio: {len(portfolio['positions'])} positions "
                 f"from {self.filepath}")
        return portfolio

    def save(self, portfolio: dict) -> None:
        with open(self.filepath, "w") as f:
            json.dump(portfolio, f, indent=2, default=str)
        log.info(f"Portfolio saved → {self.filepath}")

    def get_active_positions(self, portfolio: dict) -> list:
        return [p for p in portfolio["positions"] if p["status"] == "active"]

    def mark_triggered(
        self,
        portfolio: dict,
        ticker: str,
        exit_price: float,
        exit_reason: str,
    ) -> dict:
        today = date.today().isoformat()
        for pos in portfolio["positions"]:
            if pos["ticker"] == ticker and pos["status"] == "active":
                pos["status"]      = "stopped"
                pos["exit_price"]  = round(exit_price, 4)
                pos["exit_date"]   = today
                pos["exit_reason"] = exit_reason
                log.info(f"  {ticker}: marked as stopped at ${exit_price:.2f} ({exit_reason})")
        return portfolio


def create_sample_portfolio() -> None:
    """Write a sample portfolio.json so users can see the format."""
    sample = {
        "formation_date":    date.today().isoformat(),
        "holding_end_date":  str(pd.Timestamp.today() + pd.DateOffset(months=12))[:10],
        "stop_loss_pct":     0.10,
        "notes":             "12M lookback, 12M holding, EW, 10-stock portfolio",
        "positions": [
            {
                "ticker":      "NVDA",  "name": "NVIDIA Corp",
                "entry_price": 495.00, "entry_date": date.today().isoformat(),
                "shares":      20.20,  "weight_pct": 10.0,
                "status":      "active",
                "stop_price":  445.50, "exit_price": None,
                "exit_date":   None,   "exit_reason": None,
            },
            {
                "ticker":      "META",  "name": "Meta Platforms",
                "entry_price": 374.00, "entry_date": date.today().isoformat(),
                "shares":      26.74,  "weight_pct": 10.0,
                "status":      "active",
                "stop_price":  336.60, "exit_price": None,
                "exit_date":   None,   "exit_reason": None,
            },
        ]
    }
    with open("portfolio_sample.json", "w") as f:
        json.dump(sample, f, indent=2)
    print("Sample portfolio written to portfolio_sample.json")
    print("Rename to portfolio.json and add your actual positions.")


# ═══════════════════════════════════════════════════════════════════════════
# Price Fetcher
# ═══════════════════════════════════════════════════════════════════════════

class PriceFetcher:
    """Download today's OHLCV data from Yahoo Finance."""

    def fetch_today(self, tickers: list) -> pd.DataFrame:
        """
        Download the most recent 5 days for each ticker and return
        the latest available row (handles weekends / holidays gracefully).

        Returns a DataFrame indexed by ticker with columns:
          open, high, low, close, volume
        """
        if not tickers:
            return pd.DataFrame()

        log.info(f"Fetching prices for {len(tickers)} tickers …")
        try:
            raw = yf.download(
                tickers     = tickers,
                period      = "5d",
                auto_adjust = True,
                progress    = False,
                group_by    = "column",
            )
        except Exception as e:
            log.error(f"Price download failed: {e}")
            return pd.DataFrame()

        if raw.empty:
            log.warning("No price data returned.")
            return pd.DataFrame()

        # Normalise multi-vs-single ticker response
        result = {}
        if isinstance(raw.columns, pd.MultiIndex):
            for ticker in tickers:
                if ticker in raw["Close"].columns:
                    latest = raw.xs(ticker, axis=1, level=1).dropna().iloc[-1]
                    result[ticker] = {
                        "open":  float(latest.get("Open",  np.nan)),
                        "close": float(latest.get("Close", np.nan)),
                        "date":  str(latest.name.date()) if hasattr(latest, "name") else None,
                    }
        else:
            # Single ticker
            ticker = tickers[0]
            latest = raw.dropna().iloc[-1]
            result[ticker] = {
                "open":  float(latest.get("Open",  np.nan)),
                "close": float(latest.get("Close", np.nan)),
                "date":  str(latest.name.date()) if hasattr(latest, "name") else None,
            }

        df = pd.DataFrame(result).T
        log.info(f"  Prices fetched for {len(df)} tickers (latest date: "
                 f"{df['date'].iloc[0] if not df.empty else 'N/A'})")
        return df


# ═══════════════════════════════════════════════════════════════════════════
# Stop-Loss Engine (3-case logic from the paper)
# ═══════════════════════════════════════════════════════════════════════════

class StopLossEngine:
    """
    Applies the Han, Zhou & Zhu (2014) 3-case stop-loss rule.

    Case 1: Open > stop  AND  Close > stop → HOLD
    Case 2: Open > stop  AND  Close ≤ stop → TRIGGERED (sell at stop price)
    Case 3: Open ≤ stop                    → TRIGGERED (sell at open, may exceed L%)
    """

    def __init__(self, stop_loss_pct: float = STOP_LOSS_PCT):
        self.L = stop_loss_pct

    def check_position(
        self,
        ticker:      str,
        entry_price: float,
        stop_price:  float,
        today_open:  float,
        today_close: float,
    ) -> dict:
        """
        Evaluate one position for today.

        Returns a dict with:
          status    : "hold" | "triggered_case2" | "triggered_case3"
          exit_price: price at which to sell (or None if holding)
          message   : human-readable description
          r_open    : return from entry to today's open
          r_close   : return from entry to today's close
        """
        result = {
            "ticker":      ticker,
            "entry_price": entry_price,
            "stop_price":  stop_price,
            "today_open":  today_open,
            "today_close": today_close,
            "r_open":      (today_open  - entry_price) / entry_price,
            "r_close":     (today_close - entry_price) / entry_price,
            "status":      None,
            "exit_price":  None,
            "message":     None,
        }

        # ── Case 3: Gap-down open ─────────────────────────────────────────
        if today_open <= stop_price:
            result["status"]     = "triggered_case3"
            result["exit_price"] = today_open
            result["message"]    = (
                f"CASE 3 GAP-DOWN: {ticker} opened at ${today_open:.2f} "
                f"({result['r_open']:+.2%} from entry ${entry_price:.2f}), "
                f"already below stop ${stop_price:.2f}. "
                f"SELL AT OPEN ${today_open:.2f}."
            )

        # ── Case 2: Intraday breach ───────────────────────────────────────
        elif today_close <= stop_price:
            result["status"]     = "triggered_case2"
            result["exit_price"] = stop_price   # sell exactly at stop level
            result["message"]    = (
                f"CASE 2 INTRADAY: {ticker} closed at ${today_close:.2f} "
                f"({result['r_close']:+.2%} from entry), below stop ${stop_price:.2f}. "
                f"Sell order was placed at exactly ${stop_price:.2f}."
            )

        # ── Case 1: Hold ─────────────────────────────────────────────────
        else:
            buffer_pct = (today_close - stop_price) / entry_price
            result["status"]  = "hold"
            result["message"] = (
                f"HOLD: {ticker} at ${today_close:.2f} "
                f"({result['r_close']:+.2%} from entry). "
                f"Stop ${stop_price:.2f} — buffer remaining: {buffer_pct:+.2%}."
            )

        return result


# ═══════════════════════════════════════════════════════════════════════════
# Email Alerts
# ═══════════════════════════════════════════════════════════════════════════

class EmailAlerter:
    """Sends stop-loss trigger alerts via SMTP."""

    def __init__(self, config: dict = EMAIL_CONFIG):
        self.cfg     = config
        self.enabled = config.get("enabled", False)

    def send_alert(self, triggered: list, status_rows: list) -> None:
        if not self.enabled or not triggered:
            return

        subject = f"STOP-LOSS ALERT: {len(triggered)} position(s) triggered - {date.today()}"

        body_lines = [
            f"Stop-Loss Monitor - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "=" * 60,
            f"{len(triggered)} POSITION(S) TRIGGERED:",
            "",
        ]
        for r in triggered:
            body_lines.append(f"  [{r['status'].upper()}]  {r['ticker']}")
            body_lines.append(f"    Entry: ${r['entry_price']:.2f}")
            body_lines.append(f"    Stop:  ${r['stop_price']:.2f}")
            body_lines.append(f"    Exit:  ${r['exit_price']:.2f}")
            body_lines.append(f"    {r['message']}")
            body_lines.append("")

        body_lines += ["", "FULL PORTFOLIO STATUS:", "=" * 60]
        for r in status_rows:
            icon = "[SELL]" if "triggered" in r["status"] else "[HOLD]"
            body_lines.append(
                f"  {icon} {r['ticker']:6s}  close=${r['today_close']:.2f}  "
                f"ret={r['r_close']:+.1%}  status={r['status']}"
            )

        body = "\n".join(body_lines)

        try:
            msg = MIMEMultipart()
            msg["From"]    = self.cfg["sender"]
            msg["To"]      = self.cfg["recipient"]
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP(self.cfg["smtp_host"], self.cfg["smtp_port"]) as s:
                s.starttls()
                s.login(self.cfg["sender"], self.cfg["password"])
                s.sendmail(self.cfg["sender"], self.cfg["recipient"], msg.as_string())

            log.info(f"Alert email sent to {self.cfg['recipient']}")
        except Exception as e:
            log.error(f"Email send failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# Audit Logger
# ═══════════════════════════════════════════════════════════════════════════

class AuditLogger:
    """Appends every daily check result to a CSV audit trail."""

    COLUMNS = [
        "check_date", "ticker", "entry_price", "stop_price",
        "today_open", "today_close", "r_open_pct", "r_close_pct",
        "status", "exit_price", "message",
    ]

    def __init__(self, filepath: str = AUDIT_LOG_FILE):
        self.filepath = filepath
        if not os.path.exists(filepath):
            with open(filepath, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.COLUMNS).writeheader()

    def log_row(self, result: dict) -> None:
        row = {
            "check_date":  date.today().isoformat(),
            "ticker":      result["ticker"],
            "entry_price": result["entry_price"],
            "stop_price":  result["stop_price"],
            "today_open":  result.get("today_open",  ""),
            "today_close": result.get("today_close", ""),
            "r_open_pct":  f"{result.get('r_open', 0) * 100:.2f}",
            "r_close_pct": f"{result.get('r_close', 0) * 100:.2f}",
            "status":      result.get("status", ""),
            "exit_price":  result.get("exit_price", ""),
            "message":     result.get("message", ""),
        }
        with open(self.filepath, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.COLUMNS).writerow(row)


# ═══════════════════════════════════════════════════════════════════════════
# Main Monitor Runner
# ═══════════════════════════════════════════════════════════════════════════

class StopLossMonitorRunner:
    """Orchestrates the full daily monitoring workflow."""

    def __init__(self, portfolio_file: str = PORTFOLIO_FILE):
        self.portfolio_mgr = PortfolioManager(filepath=portfolio_file)
        self.price_fetcher = PriceFetcher()
        self.engine        = StopLossEngine()
        self.emailer       = EmailAlerter()
        self.auditor       = AuditLogger()

    def run(self, status_only: bool = False) -> None:
        """
        Execute the full daily stop-loss check.

        status_only=True: print current status without sending alerts
                          or modifying the portfolio file.
        """
        log.info("=" * 60)
        log.info(f"  STOP-LOSS MONITOR - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        log.info(f"  Portfolio: {self.portfolio_mgr.filepath}")
        log.info("=" * 60)

        # 1. Load portfolio
        try:
            portfolio = self.portfolio_mgr.load()
        except FileNotFoundError as e:
            log.error(e)
            return

        active    = self.portfolio_mgr.get_active_positions(portfolio)

        if not active:
            log.info("No active positions to monitor. Done.")
            return

        stop_pct = float(portfolio.get("stop_loss_pct", STOP_LOSS_PCT))
        log.info(f"Active positions: {len(active)} | Stop-loss level: {stop_pct:.0%}")

        # 2. Fetch today's prices
        tickers = [p["ticker"] for p in active]
        prices  = self.price_fetcher.fetch_today(tickers)

        if prices.empty:
            log.error("Could not fetch prices - aborting check.")
            return

        # 3. Evaluate each position
        results   = []
        triggered = []

        for pos in active:
            ticker = pos["ticker"]

            if ticker not in prices.index:
                log.warning(f"  {ticker}: No price data available today - skipping.")
                continue

            today_open  = float(prices.loc[ticker, "open"])
            today_close = float(prices.loc[ticker, "close"])

            if np.isnan(today_open) or np.isnan(today_close):
                log.warning(f"  {ticker}: NaN price - skipping.")
                continue

            check = self.engine.check_position(
                ticker      = ticker,
                entry_price = float(pos["entry_price"]),
                stop_price  = float(pos["stop_price"]),
                today_open  = today_open,
                today_close = today_close,
            )

            results.append(check)
            self.auditor.log_row(check)
            log.info(f"  {check['message']}")

            if "triggered" in check["status"]:
                triggered.append(check)

        # 4. Print summary table
        self._print_summary(results, portfolio)

        if status_only:
            log.info("Status-only mode - no portfolio changes or alerts sent.")
            return

        # 5. Update portfolio file for triggered positions
        if triggered:
            for t in triggered:
                portfolio = self.portfolio_mgr.mark_triggered(
                    portfolio,
                    ticker      = t["ticker"],
                    exit_price  = t["exit_price"],
                    exit_reason = t["status"],
                )
            self.portfolio_mgr.save(portfolio)

        # 6. Send email alerts
        if triggered:
            self.emailer.send_alert(triggered, results)
            log.info(f"\n{'!'*60}")
            log.info(f"  ACTION REQUIRED: {len(triggered)} stop-loss(es) triggered!")
            log.info(f"  See details above. Place sell orders immediately.")
            log.info(f"{'!'*60}")
        else:
            log.info("\n[OK] All positions within stop-loss limits. No action needed.")

    def _print_summary(self, results: list, portfolio: dict) -> None:
        """Print a clean summary table to the console."""
        print(f"\n{'='*75}")
        print(f"  PORTFOLIO STATUS - {date.today()}")
        print(f"{'='*75}")
        print(f"  {'Ticker':<6}  {'Entry':>7}  {'Stop':>7}  {'Open':>7}  "
              f"{'Close':>7}  {'Ret%':>7}  {'Buffer%':>8}  Status")
        print(f"  {'='*6}  {'='*7}  {'='*7}  {'='*7}  "
              f"{'='*7}  {'='*7}  {'='*8}  {'='*20}")
        for r in results:
            buffer = (r["today_close"] - r["stop_price"]) / r["entry_price"] * 100
            flag   = "SELL!" if "triggered" in r["status"] else "Hold"
            print(
                f"  {r['ticker']:<6}  ${r['entry_price']:>6.2f}  "
                f"${r['stop_price']:>6.2f}  ${r['today_open']:>6.2f}  "
                f"${r['today_close']:>6.2f}  {r['r_close']*100:>+6.1f}%  "
                f"{buffer:>+7.1f}%  {flag}"
            )
        print(f"{'='*75}\n")


# ═══════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Daily momentum stop-loss monitor (Han et al. 2014)"
    )
    parser.add_argument(
        "--portfolio", type=str, default=PORTFOLIO_FILE,
        help=f"Path to the portfolio JSON file (default: {PORTFOLIO_FILE})"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Print current status only - no alerts, no portfolio changes"
    )
    parser.add_argument(
        "--create-sample", action="store_true",
        help="Write a sample portfolio.json template and exit"
    )
    args = parser.parse_args()

    if args.create_sample:
        create_sample_portfolio()
        return

    runner = StopLossMonitorRunner(portfolio_file=args.portfolio)
    runner.run(status_only=args.status)


if __name__ == "__main__":
    main()
