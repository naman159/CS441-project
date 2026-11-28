"""Minute-level index CFD data from HistData.com (free, 2010-present).

This closes the gap the reviewer flagged: European index levels *at the U.S.
open* for 2010-2022. HistData publishes 1-minute bars for index CFDs that
track the futures (DAX, CAC, FTSE, Euro Stoxx 50, S&P 500, Nikkei, Hang Seng).

Timestamps: HistData's spec says "EST WITHOUT daylight-saving adjustments"
(fixed UTC-5), but that is WRONG for these files. Evidence: (1) the CME
daily futures halt ends at 18:00 in the raw stamps in both January and July;
(2) S&P CFD 09:25-vs-16:00 returns correlate 0.989 with SPY's opening gap in
summer when stamps are read as America/New_York, but only 0.77 when read as
fixed UTC-5 (winter: 0.984 either way). We therefore read them as New York
local time; `validate()` re-checks this every run (summer vs winter).

From the minute bars we keep only daily snapshots (the raw minute files are
large and HistData's licence does not allow redistribution, so they are
git-ignored):

  p_pre     close of the last bar starting <= 09:24 ET (price by 09:25 ET)
  p_us_cls  close of the last bar starting <= 15:59 ET
  p_eu_cls  close of the last bar before the local European cash close
            (17:30 Frankfurt/Paris, 16:30 London); EU symbols only

A snapshot is NaN if its bar is more than MAX_LAG_MIN minutes stale.

    python -m src.histdata            # download missing files + build snapshots
    python -m src.histdata --validate
"""

import argparse
import io
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as C

RAW = C.ROOT / "data" / "histdata_raw"     # git-ignored
SNAP = C.ROOT / "data" / "histdata_snap"   # small derived daily snapshots
BASE = "https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}

# name -> (histdata symbol, local cash-close tz, local close time or None)
SYMBOLS = {
    "dax":      ("GRXEUR", "Europe/Berlin", "17:30"),
    "cac":      ("FRXEUR", "Europe/Paris",  "17:30"),
    "ftse":     ("UKXGBP", "Europe/London", "16:30"),
    "stoxx50":  ("ETXEUR", "Europe/Berlin", "17:30"),
    "spx":      ("SPXUSD", None, None),
    "nikkei":   ("JPXJPY", None, None),
    "hangseng": ("HKXHKD", None, None),
}
FIRST_YEAR = 2010
MAX_LAG_MIN = 30
PRE_TIME = "09:24"     # bar starting 09:24 closes 09:25 ET: 5 min before the open
ET = "America/New_York"


# ------------------------------------------------------------------ download
def _periods(sym: str):
    html = requests.get(f"{BASE}/{sym.lower()}", headers=UA, timeout=60).text
    found = set(re.findall(rf"1-minute-bar-quotes/{sym.lower()}/(\d{{4}}(?:/\d{{1,2}})?)", html))
    return sorted(found, key=lambda s: tuple(int(x) for x in s.split("/")))


def _download(sym: str, period: str) -> bytes:
    page = f"{BASE}/{sym.lower()}/{period}"
    html = requests.get(page, headers=UA, timeout=60).text
    tk = re.search(r'name="tk" id="tk" value="([0-9a-f]+)"', html).group(1)
    yr, *mo = period.split("/")
    form = {"tk": tk, "date": yr, "datemonth": yr + (f"{int(mo[0]):02d}" if mo else ""),
            "platform": "ASCII", "timeframe": "M1", "fxpair": sym}
    r = requests.post("https://www.histdata.com/get.php", data=form,
                      headers={**UA, "Referer": page}, timeout=120)
    r.raise_for_status()
    if not r.content.startswith(b"PK"):
        raise RuntimeError(f"{sym} {period}: not a zip")
    return r.content


def download_all(refresh_current_year=True):
    this_year = pd.Timestamp.today().year
    for name, (sym, _, _) in SYMBOLS.items():
        d = RAW / sym
        d.mkdir(parents=True, exist_ok=True)
        periods = _periods(sym)
        for period in periods:
            if int(period[:4]) < FIRST_YEAR:
                continue
            path = d / f"{sym}_{period.replace('/', '_')}.zip"
            # Re-fetch only the latest (still-growing) month of the current year.
            latest = int(period[:4]) == this_year and period == periods[-1]
            if path.exists() and not (refresh_current_year and latest):
                continue
            for attempt in range(4):
                try:
                    path.write_bytes(_download(sym, period))
                    break
                except Exception as e:  # noqa: BLE001 - retry any network hiccup
                    print(f"  retry {sym} {period}: {e}")
                    time.sleep(5 * (attempt + 1))
            if not path.exists():
                print(f"  !! {name} {period}: unavailable, skipped (re-run later to retry)")
                continue
            print(f"  {name:9s} {period:8s} {path.stat().st_size/1e6:5.1f} MB")
            time.sleep(1.0)  # be polite


# ------------------------------------------------------------------ parsing
def load_minutes(sym: str) -> pd.Series:
    """All minute closes for a symbol, indexed by UTC timestamp (bar start)."""
    parts = []
    for z in sorted((RAW / sym).glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".csv"))
            df = pd.read_csv(io.BytesIO(zf.read(name)), sep=";", header=None,
                             names=["dt", "o", "h", "l", "c", "v"], usecols=["dt", "c"])
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    ts = pd.to_datetime(df["dt"], format="%Y%m%d %H%M%S")
    # New York local time WITH DST (see module docstring). The repeated / skipped
    # hour at DST changes (01:00-02:00 ET overnight) is dropped; never near 09:25.
    ts = ts.dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    s = pd.Series(df["c"].values, index=pd.DatetimeIndex(ts))
    s = s[s.index.notna()].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    # Drop isolated bad prints (e.g. a DAX bar at 4x the index): >10% away from
    # the median of the surrounding 31 bars.
    med = s.rolling(31, center=True, min_periods=5).median()
    bad = (np.log(s / med)).abs() > 0.10
    return s[~bad]


def _snapshot(s: pd.Series, dates: pd.DatetimeIndex, tz: str, hhmm: str):
    """Close of the last bar starting at or before `hhmm` local time on each date."""
    h, m = map(int, hhmm.split(":"))
    target = (dates + pd.Timedelta(hours=h, minutes=m)).tz_localize(tz).tz_convert("UTC")
    i = np.searchsorted(s.index.values, target.values, side="right") - 1
    ok = i >= 0
    px = np.where(ok, s.values[np.clip(i, 0, None)], np.nan)
    lag = np.where(ok, (target.values - s.index.values[np.clip(i, 0, None)]) / np.timedelta64(1, "m"), np.inf)
    px[lag > MAX_LAG_MIN] = np.nan
    return px, lag


def _snapshot_ref_close(s: pd.Series, dates: pd.DatetimeIndex, tz: str, hhmm: str):
    """Reference close for day P (only ever used as the *previous* day, so a bar a
    few minutes after the close carries no day-T information). Nearest bar to
    `hhmm`: backward <=30 min, else forward <=30 min (feed gaps), else backward
    <=181 min (13:00 ET half-days)."""
    back, lag = _snapshot(s, dates, tz, hhmm)
    h, m = map(int, hhmm.split(":"))
    target = (dates + pd.Timedelta(hours=h, minutes=m)).tz_localize(tz).tz_convert("UTC")
    j = np.searchsorted(s.index.values, target.values, side="right")
    okj = j < len(s)
    fwd_lag = np.where(okj, (s.index.values[np.clip(j, None, len(s) - 1)] - target.values)
                       / np.timedelta64(1, "m"), np.inf)
    fwd = np.where(okj & (fwd_lag <= MAX_LAG_MIN), s.values[np.clip(j, None, len(s) - 1)], np.nan)
    out = np.where(np.isfinite(back), back, fwd)
    i = np.searchsorted(s.index.values, target.values, side="right") - 1
    half = np.where((i >= 0) & (lag <= 181), s.values[np.clip(i, 0, None)], np.nan)
    return np.where(np.isfinite(out), out, half)


def build_snapshots():
    SNAP.mkdir(parents=True, exist_ok=True)
    for name, (sym, tz, close) in SYMBOLS.items():
        s = load_minutes(sym)
        et_dates = pd.DatetimeIndex(np.unique(s.index.tz_convert(ET).tz_localize(None).normalize()))
        out = pd.DataFrame(index=et_dates)
        out["p_pre"], out["lag_pre"] = _snapshot(s, et_dates, ET, PRE_TIME)
        out["p_us_cls"] = _snapshot_ref_close(s, et_dates, ET, "15:59")
        if tz:
            h, m = map(int, close.split(":"))
            out["p_eu_cls"] = _snapshot_ref_close(s, et_dates, tz, f"{h:02d}:{m-1:02d}" if m else f"{h-1:02d}:59")
        out.index.name = "Date"
        out = out.dropna(how="all", subset=[c for c in out.columns if c.startswith("p_")])
        out = repair_scale(name, out)
        out.drop(columns="lag_pre").to_csv(SNAP / f"{name}.csv")
        print(f"  {name:9s} {out.index[0].date()}..{out.index[-1].date()} days={len(out)} "
              f"p_pre missing={out.p_pre.isna().mean():.1%}")


YAHOO = {"dax": "^GDAXI", "cac": "^FCHI", "ftse": "^FTSE", "stoxx50": "^STOXX50E",
         "spx": "^GSPC", "nikkei": "^N225", "hangseng": "^HSI"}


def _ratio_to_cash(name: str, snap: pd.DataFrame) -> pd.Series:
    """CFD level at 09:25 ET / last Yahoo cash close before it (~1.0 when healthy)."""
    from .data import load_daily
    y = load_daily(YAHOO[name])["Close"]
    i = np.searchsorted(y.index.values, snap.index.values, side="left") - 1
    return pd.Series(snap["p_pre"].values / y.values[np.clip(i, 0, None)], index=snap.index)


def repair_scale(name: str, snap: pd.DataFrame) -> pd.DataFrame:
    """The DAX CFD feed is quoted at ~0.27x the index from 2020-06-15 to
    2023-12-01 (an instrument/scale switch). Ratios inside that stretch are
    fine, but any window spanning a switch is garbage. Rescale each date by the
    rolling-median CFD/cash ratio when it is >10% from 1, and blank the dates
    adjacent to a switch (prices within a switch day may mix scales)."""
    ratio = _ratio_to_cash(name, snap)
    scale = ratio.rolling(21, center=True, min_periods=5).median()
    off = (scale - 1).abs() > 0.10
    if not off.any():
        return snap
    p_cols = [c for c in snap.columns if c.startswith("p_")]
    snap = snap.copy()
    snap.loc[off, p_cols] = snap.loc[off, p_cols].div(scale[off], axis=0)
    regime = off.astype(int)
    switch = regime.diff().fillna(0) != 0
    bad = switch | switch.shift(-1, fill_value=False) | switch.shift(1, fill_value=False)
    snap.loc[bad, p_cols] = np.nan
    print(f"  {name}: rescaled {int(off.sum())} days, blanked {int(bad.sum())} days around "
          f"{list(snap.index[switch].date)}")
    return snap


def load_snapshot(name: str) -> pd.DataFrame:
    return pd.read_csv(SNAP / f"{name}.csv", index_col="Date", parse_dates=True)


# ------------------------------------------------------------------ validation
def validate():
    """Level agreement with Yahoo cash indices (all symbols) and, for European
    symbols, correlation of close-to-close returns at the cash close."""
    from .data import load_daily
    rows = []
    for name, (sym, tz, _) in SYMBOLS.items():
        snap = load_snapshot(name)
        ratio = _ratio_to_cash(name, snap).dropna()
        row = {"symbol": name, "first": snap.index[0].date(), "last": snap.index[-1].date(),
               "days": len(snap), "pre_missing_pct": 100 * snap.p_pre.isna().mean(),
               "median_level_vs_cash_pct": 100 * (ratio - 1).median(),
               "p99_abs_level_vs_cash_pct": 100 * (ratio - 1).abs().quantile(0.99)}
        if tz:
            y = load_daily(YAHOO[name])["Close"]
            b = pd.concat([snap["p_eu_cls"], y], axis=1, keys=["cfd", "cash"], sort=True).dropna()
            r = np.log(b).diff().dropna()
            row["corr_returns_at_eu_close"] = r.cfd.corr(r.cash)
        rows.append(row)
    rep = pd.DataFrame(rows).set_index("symbol")
    # Timezone check: S&P CFD 09:25 ET vs prior 16:00 ET must track SPY's opening
    # gap equally well in summer (EDT) and winter (EST).
    spy = load_daily("SPY")
    gap = np.log(spy.Open / spy.Close.shift())
    sn = load_snapshot("spx")
    f = np.log(sn.p_pre / sn.p_us_cls.shift())
    b = pd.concat([f, gap], axis=1, keys=["f", "g"], sort=True).dropna()
    summer = b[b.index.month.isin(range(4, 11))]
    winter = b[b.index.month.isin([12, 1, 2])]
    rep.loc["spx", "tz_check_corr_summer"] = summer.f.corr(summer.g)
    rep.loc["spx", "tz_check_corr_winter"] = winter.f.corr(winter.g)
    rep.to_csv(C.RESULTS_DIR / "histdata_validation.csv")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    if not a.no_download:
        download_all()
    build_snapshots()
    if a.validate:
        print(validate().round(3).to_string())
