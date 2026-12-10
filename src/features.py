"""Leakage-free alignment of international markets onto U.S. trading days.

For every U.S. trading day T (with previous U.S. trading day P) we build only
features observable at 09:30 ET on T. See config.py for the timing argument.

Alignment is done by *session date* with as-of lookups, never by forward-
filling a joined frame, so holidays are handled explicitly:

  Asia, session dates d in (P, T]   -> closed before 09:30 ET on T  (usable)
  Europe, session date d == T       -> only the OPEN is known at 09:30 ET
  Europe, session dates d < T       -> fully known (closes are used lagged)

If a market is closed on T (local holiday) its same-day features are 0 and a
`*_closed` flag is set; the next session's since-last-U.S.-close return then
naturally spans the gap.
"""

import numpy as np
import pandas as pd

from . import config as C
from .data import load_daily


def _asof_idx(sessions: pd.DatetimeIndex, dates: pd.DatetimeIndex, strict: bool):
    """Position of the last session <= date (or < date if strict); -1 if none."""
    side = "left" if strict else "right"
    return np.searchsorted(sessions.values, dates.values, side=side) - 1


def _take(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = arr[np.clip(idx, 0, None)].astype(float)
    out[idx < 0] = np.nan
    return out


def asia_features(name: str, df: pd.DataFrame, T: pd.DatetimeIndex,
                  P: pd.DatetimeIndex, use_open: bool) -> pd.DataFrame:
    s = df.index
    i_T = _asof_idx(s, T, strict=False)   # last session with date <= T
    i_P = _asof_idx(s, P, strict=False)   # last session with date <= P
    c = df["Close"].values
    o = df["Open"].values
    open_today = _take(s.values.astype("int64"), i_T) == T.values.astype("int64")
    out = pd.DataFrame(index=T)
    # Return accumulated since the last session that closed before the
    # previous U.S. close -> "what Asia did overnight".
    out[f"{name}_ret"] = np.log(_take(c, i_T) / _take(c, i_P))
    if use_open:
        oc = np.log(_take(c, i_T) / _take(o, i_T))
        out[f"{name}_oc"] = np.where(open_today, oc, 0.0)  # intraday move on T
    out[f"{name}_closed"] = (~open_today).astype(float)
    return out


def europe_features(name: str, df: pd.DataFrame, T: pd.DatetimeIndex,
                    P: pd.DatetimeIndex, use_open: bool) -> pd.DataFrame:
    s = df.index
    i_prevT = _asof_idx(s, T, strict=True)   # last session strictly before T
    i_prevP = _asof_idx(s, P, strict=True)   # last session strictly before P
    c = df["Close"].values
    out = pd.DataFrame(index=T)
    if use_open:
        i_T = _asof_idx(s, T, strict=False)
        open_today = _take(s.values.astype("int64"), i_T) == T.values.astype("int64")
        gap = np.log(_take(df["Open"].values, i_T) / _take(c, i_prevT))
        out[f"{name}_gap"] = np.where(open_today, gap, 0.0)  # Europe open vs its last close
        out[f"{name}_closed"] = (~open_today).astype(float)
    # Lagged: the European session(s) that completed before T.
    out[f"{name}_lag"] = np.log(_take(c, i_prevT) / _take(c, i_prevP))
    return out


def us_features(spy: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    o, c = spy["Open"], spy["Close"]
    cc = np.log(c / c.shift(1))
    out = pd.DataFrame(index=spy.index)
    # --- prior-day U.S. information (known at the close of P) ---
    out["spy_oc_lag"] = np.log(c / o).shift(1)
    out["spy_cc_lag"] = cc.shift(1)
    out["spy_cc5_lag"] = cc.rolling(5).sum().shift(1)
    out["spy_rv5"] = cc.rolling(5).std().shift(1)
    out["spy_rv20"] = cc.rolling(20).std().shift(1)
    v = vix["Close"].reindex(spy.index).ffill()
    out["vix_lag"] = np.log(v).shift(1)
    out["vix_chg_lag"] = np.log(v / v.shift(1)).shift(1)
    # --- the U.S. opening gap (known at 09:30:00 on T, the prediction time) ---
    out["spy_gap"] = np.log(o / c.shift(1))
    return out


# Minute-data (HistData) features: prefixes chosen so the rules above never match them.
PRE_EU = ["dax", "cac", "ftse"]          # proposal: pre-U.S.-open FTSE, DAX, CAC
PRE_ASIA_FUT = ["nikkei"]   # futures trade on after the cash close (HSI CFD data only starts mid-2013)


def preopen_features(T: pd.DatetimeIndex, P: pd.DatetimeIndex) -> pd.DataFrame:
    """Levels observed by 09:25 ET on T from HistData minute bars.

      pre_<eu>   log(level@09:25 ET on T / level at the previous European cash close)
                 -> the proposal's "pre-U.S.-open return" of FTSE/DAX/CAC
      on_<eu>    log(level@09:25 ET on T / level@16:00 ET on P)  (same window as the SPY gap)
      fut_<asia> log(level@09:25 ET on T / level@16:00 ET on P)  (Asian futures, overnight)
      pre_spx    log(S&P futures@09:25 ET on T / @16:00 ET on P)  (U.S. pre-market)
    Missing snapshots (holidays, feed gaps) become 0 with a `*_missing` flag.
    """
    from .histdata import SNAP, load_snapshot
    out = pd.DataFrame(index=T)
    if not (SNAP / "dax.csv").exists():
        return out  # minute data not downloaded: these groups are simply empty

    def at(series, dates):
        return series.reindex(dates).values

    for name in PRE_EU + PRE_ASIA_FUT + ["spx"]:
        sn = load_snapshot(name)
        pre_T = at(sn["p_pre"], T)
        us_P = at(sn["p_us_cls"], P)
        cols = {}
        if name in PRE_EU:
            eu = sn["p_eu_cls"].dropna()
            i = _asof_idx(eu.index, T, strict=True)       # last European close strictly before T
            cols[f"pre_{name}"] = np.log(pre_T / _take(eu.values, i))
            cols[f"on_{name}"] = np.log(pre_T / us_P)
        elif name == "spx":
            cols["pre_spx"] = np.log(pre_T / us_P)
        else:
            cols[f"fut_{name}"] = np.log(pre_T / us_P)
        for c, v in cols.items():
            miss = ~np.isfinite(v)
            out[c] = np.where(miss, 0.0, v)
            out[f"{c}_missing"] = miss.astype(float)
    return out


def feature_groups(columns) -> dict[str, list[str]]:
    asia = [m for m, (_, r, _) in C.MARKETS.items() if r == "asia"]
    eu = [m for m, (_, r, _) in C.MARKETS.items() if r == "europe"]
    g = {
        "asia": [c for c in columns if c.split("_")[0] in asia],
        "europe_open": [c for c in columns if c.split("_")[0] in eu
                        and (c.endswith("_gap") or c.endswith("_closed"))],
        "europe_lag": [c for c in columns if c.split("_")[0] in eu and c.endswith("_lag")],
        "us_lag": [c for c in columns if c.startswith(("spy_", "vix_")) and c != "spy_gap"],
        "us_gap": ["spy_gap"],
        "europe_preopen": [c for c in columns if c.startswith("pre_") and c.split("_")[1] in PRE_EU],
        "europe_overnight": [c for c in columns if c.startswith("on_")],
        "asia_futures": [c for c in columns if c.startswith("fut_")],
        "us_premarket": [c for c in columns if c.startswith("pre_spx")],
    }
    return g


# Ablation ladder. The proposal's spec: Asia only, Europe only (pre-U.S.-open
# returns), all international, all + prior-day U.S. The rest are extensions.
ABLATIONS = {
    "Asia only":                           ["asia"],
    "Europe open gap only (daily data)":   ["europe_open"],
    "Europe pre-open to 09:25 ET":         ["europe_preopen"],
    "All international":                   ["asia", "europe_preopen", "europe_lag"],
    "All intl + prior-day U.S. (spec)":    ["asia", "europe_preopen", "europe_lag", "us_lag"],
    "Spec + Asian futures + EU overnight": ["asia", "europe_preopen", "europe_lag", "us_lag",
                                            "asia_futures", "europe_overnight"],
    "Prior-day U.S. only":                 ["us_lag"],
    "U.S. pre-market (S&P futures) only":  ["us_premarket"],
    "Everything (+ futures, U.S. pre-market, gap)": [
        "asia", "europe_open", "europe_preopen", "europe_lag", "us_lag", "asia_futures",
        "europe_overnight", "us_premarket", "us_gap"],
}
MAIN_FEATURE_SET = "All intl + prior-day U.S. (spec)"
# Fallback when the minute data has not been downloaded.
DAILY_ONLY_MAIN = ["asia", "europe_open", "europe_lag", "us_lag"]


def cols_for(groups: dict, names: list[str]) -> list[str]:
    return [c for n in names for c in groups[n]]


def _features(spy: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    T = spy.index
    P = T.to_series().shift(1)
    T, P = T[1:], pd.DatetimeIndex(P.iloc[1:].values)
    parts = [us_features(spy, vix).loc[T]]
    for name, (ticker, region, use_open) in C.MARKETS.items():
        df = load_daily(ticker)
        fn = asia_features if region == "asia" else europe_features
        parts.append(fn(name, df, T, P, use_open))
    parts.append(preopen_features(T, P))
    return pd.concat(parts, axis=1)


def live_features(today: pd.Timestamp) -> pd.Series:
    """Features for a U.S. day that has not opened yet (no SPY row for it).

    Every non-gap feature only uses U.S. data up to the previous close, so a
    placeholder NaN row for `today` is enough. Foreign sessions dated after
    `today` are ignored by the as-of lookups, and for Europe's in-progress
    session on `today` only its Open is read (never the partial Close).
    """
    today = pd.Timestamp(today).normalize()
    spy = load_daily(C.AUX_TICKERS["spy"])
    spy = spy[spy.index < today]
    spy.loc[today] = np.nan
    X = _features(spy, load_daily(C.AUX_TICKERS["vix"]))
    return X.loc[today]


def build_dataset(today: pd.Timestamp | None = None) -> pd.DataFrame:
    spy = load_daily(C.AUX_TICKERS["spy"])
    vix = load_daily(C.AUX_TICKERS["vix"])
    today = (today or pd.Timestamp.today()).normalize()
    spy = spy[spy.index < today]  # today's bar may be incomplete
    X = _features(spy, vix)
    T = X.index

    o, c = spy.loc[T, "Open"], spy.loc[T, "Close"]
    X["target_ret"] = np.log(c / o)
    X["y"] = (c > o).astype(int)
    X = X.loc[X.index >= C.SAMPLE_START]
    pre = [c for c in X.columns if c.startswith("pre_") and c.endswith("_missing")]
    if pre:  # stop where the (monthly-updated) minute data stops
        from .histdata import load_snapshot
        X = X.loc[: load_snapshot("dax").index.max()]
    if today is None:  # research runs use the frozen sample; the live app uses all history
        X = X.loc[: C.SAMPLE_END]
    X = X.replace([np.inf, -np.inf], np.nan).dropna()
    X.index.name = "Date"
    return X


def split(df: pd.DataFrame):
    train = df.loc[: C.TRAIN_END]
    test = df.loc[C.TEST_START:]
    return train, test


if __name__ == "__main__":
    d = build_dataset()
    d.to_parquet(C.PROCESSED)
    tr, te = split(d)
    print(d.shape, "features:", [c for c in d.columns if c not in ("y", "target_ret")])
    print(f"train {tr.index[0].date()}..{tr.index[-1].date()} n={len(tr)} up-rate={tr.y.mean():.3f}")
    print(f"test  {te.index[0].date()}..{te.index[-1].date()} n={len(te)} up-rate={te.y.mean():.3f}")
