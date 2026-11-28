"""Download and cache raw market data from Yahoo Finance.

Usage:
    python -m src.data            # download anything missing
    python -m src.data --refresh  # re-download daily data
    python -m src.data --intraday # also append to the hourly snapshot
"""

import argparse
import time

import pandas as pd
import yfinance as yf

from . import config as C


def _fname(ticker: str) -> str:
    return ticker.replace("^", "").replace(".", "_") + ".csv"


def _download(ticker: str, retries: int = 5, **kw) -> pd.DataFrame:
    for attempt in range(retries):
        df = yf.download(ticker, auto_adjust=False, progress=False,
                         multi_level_index=False, **kw)
        if not df.empty:
            return df
        time.sleep(3 * (attempt + 1))  # Yahoo rate-limits bursts
    raise RuntimeError(f"Could not download {ticker} after {retries} tries")


def all_daily_tickers():
    return [t for t, _, _ in C.MARKETS.values()] + list(C.AUX_TICKERS.values())


def download_daily(refresh: bool = False, end: str | None = None):
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for t in all_daily_tickers():
        path = C.RAW_DIR / _fname(t)
        if path.exists() and not refresh:
            continue
        df = _download(t, start=C.DOWNLOAD_START, end=end)
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df.index.name = "Date"
        df.to_csv(path)
        print(f"  {t:10s} {df.index[0].date()} .. {df.index[-1].date()}  n={len(df)}")
        time.sleep(1)


def load_daily(ticker: str) -> pd.DataFrame:
    df = pd.read_csv(C.RAW_DIR / _fname(ticker), index_col="Date", parse_dates=True)
    df = df[["Open", "High", "Low", "Close"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Drop rows Yahoo fills with NaN or non-positive prices.
    return df[(df["Close"] > 0) & df["Close"].notna()]


def snapshot_intraday():
    """Append the last ~730 days of hourly bars to a growing local snapshot."""
    C.INTRADAY_DIR.mkdir(parents=True, exist_ok=True)
    for name, t in C.INTRADAY_TICKERS.items():
        df = _download(t, period="730d", interval="1h")
        df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "Datetime"
        df = df[["Open", "High", "Low", "Close"]]
        path = C.INTRADAY_DIR / _fname(t)
        if path.exists():
            old = pd.read_csv(path, index_col="Datetime", parse_dates=True)
            old.index = pd.to_datetime(old.index, utc=True)
            df = pd.concat([old, df])
            df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_csv(path)
        print(f"  {t:10s} hourly {df.index[0]} .. {df.index[-1]}  n={len(df)}")
        time.sleep(1)


def load_intraday(ticker: str) -> pd.DataFrame:
    df = pd.read_csv(C.INTRADAY_DIR / _fname(ticker), index_col="Datetime")
    df.index = pd.to_datetime(df.index, utc=True)
    return df.astype(float).sort_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--intraday", action="store_true")
    a = ap.parse_args()
    print("Daily data:")
    download_daily(refresh=a.refresh)
    if a.intraday or not any(C.INTRADAY_DIR.glob("*.csv")):
        print("Hourly snapshot:")
        snapshot_intraday()
