"""Perturbation tests: corrupt anything NOT observable at 09:30 ET on day T and
check that the features for T do not change."""

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src.data import load_daily
from src import config as C


@pytest.fixture(scope="module")
def raw():
    spy = load_daily("SPY")
    vix = load_daily("^VIX")
    T = spy.index[2000:2400]
    P = spy.index[1999:2399]
    return spy, vix, T, P


def _feat_cols(df):
    return [c for c in df.columns if c not in ("y", "target_ret")]


def test_us_features_ignore_same_day_close(raw):
    spy, vix, T, _ = raw
    base = F.us_features(spy, vix)
    s2 = spy.copy()
    s2.loc[T, "Close"] *= 1.05      # corrupt U.S. closes on T
    v2 = vix.copy()
    v2.loc[v2.index.isin(T), "Close"] *= 2.0  # VIX close on T is post-open
    pert = F.us_features(s2, v2)
    # Features on day T may depend on closes up to T-1 only, so compare on a
    # day whose previous close was NOT perturbed: the first day in T.
    t0 = T[0]
    pd.testing.assert_series_equal(base.loc[t0], pert.loc[t0])
    # And every feature on T must not depend on day-T's close/VIX close
    s3 = spy.copy(); s3.loc[t0, "Close"] *= 1.05
    v3 = vix.copy(); v3.loc[t0, "Close"] *= 2.0
    pd.testing.assert_series_equal(base.loc[t0], F.us_features(s3, v3).loc[t0])


@pytest.mark.parametrize("name", [m for m, v in C.MARKETS.items() if v[1] == "europe"])
def test_europe_same_day_close_not_used(raw, name):
    _, _, T, P = raw
    ticker, _, use_open = C.MARKETS[name]
    df = load_daily(ticker)
    base = F.europe_features(name, df, T, P, use_open)
    # Corrupt Europe's close/high/low on day T (all happen after 09:30 ET):
    # the features for T must be unchanged (day T+1 may legitimately change).
    for t in T[::7]:
        pert = F.europe_features(name, _perturb_one(df, t), T, P, use_open)
        np.testing.assert_allclose(base.loc[t].values, pert.loc[t].values)
    # Sanity: the perturbation is visible on the NEXT U.S. day via *_lag.
    i = next(i for i in range(len(T) - 1) if T[i] in df.index)  # Europe open on T[i]
    pert = F.europe_features(name, _perturb_one(df, T[i]), T, P, use_open)
    assert not np.allclose(base.loc[T[i + 1]].values, pert.loc[T[i + 1]].values)


def _perturb_one(df, t):
    d = df.copy()
    if t in d.index:
        d.loc[t, ["Close", "High", "Low"]] *= 1.10
    return d


@pytest.mark.parametrize("name", [m for m, v in C.MARKETS.items() if v[1] == "asia"])
def test_asia_future_sessions_not_used(raw, name):
    _, _, T, P = raw
    ticker, _, use_open = C.MARKETS[name]
    df = load_daily(ticker)
    base = F.asia_features(name, df, T, P, use_open)
    for t in T[::11]:
        d = df.copy()
        d.loc[d.index > t, ["Open", "Close"]] *= 1.10  # sessions after T
        np.testing.assert_allclose(base.loc[t].values,
                                   F.asia_features(name, d, T, P, use_open).loc[t].values)


def test_label_is_open_to_close():
    d = F.build_dataset()
    spy = load_daily("SPY")
    t = d.index[500]
    assert d.loc[t, "y"] == int(spy.loc[t, "Close"] > spy.loc[t, "Open"])
    assert np.isclose(d.loc[t, "target_ret"], np.log(spy.loc[t, "Close"] / spy.loc[t, "Open"]))
    assert not d[_feat_cols(d)].isna().any().any()


def test_asian_holiday_flag():
    """Japan is closed Jan 1-3; a U.S. trading day then must flag nikkei_closed."""
    d = F.build_dataset()
    jan = d.loc["2019-01-02":"2019-01-03"]
    assert (jan["nikkei_closed"] == 1).all()
    assert (jan["nikkei_oc"] == 0).all()


def test_live_features_match_training_features():
    """The morning app must compute exactly what the model was trained on."""
    d = F.build_dataset()
    feat = _feat_cols(d)
    for t in [d.index[300], d.index[-50], d.index[-1]]:
        live = F.live_features(t)
        # spy_gap needs today's open, which live mode cannot know
        cols = [c for c in feat if c != "spy_gap"]
        np.testing.assert_allclose(live[cols].astype(float).values, d.loc[t, cols].astype(float).values)
