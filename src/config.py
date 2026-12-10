"""Project-wide configuration: tickers, date splits, feature groups.

Timing facts the leakage-free design relies on (all times US/Eastern, ET):

  * U.S. cash open 09:30, close 16:00. Prediction is made at 09:30 on day T.
  * Asian closes on local date T happen at roughly 01:00-04:00 ET on T
    (Nikkei 15:30 JST, Shanghai 15:00 CST, Hang Seng 16:00 HKT), i.e. always
    after the U.S. close on T-1 and before the U.S. open on T, under every
    daylight-saving combination (Asia does not observe DST).
  * European opens on T happen at 02:00-04:00 ET, always before 09:30.
  * European closes on T happen at 10:30-12:30 ET, i.e. AFTER the U.S. open.
    So a European daily close on T is never used for day T, only lagged.

Because every boundary above has at least ~5 hours of slack, DST changes in
the U.S./Europe can shift them but can never move them across 09:30 ET.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTRADAY_DIR = ROOT / "data" / "intraday"
PROCESSED = ROOT / "data" / "dataset.parquet"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

DOWNLOAD_START = "2008-01-01"  # extra history for look-back features
SAMPLE_START = "2011-01-01"   # first full year of HistData minute data (starts 2010-11-15)

# Chronological splits. Hyper-parameters are tuned with expanding-window CV
# inside TRAIN_END; the test block is touched exactly once.
TRAIN_END = "2022-12-31"       # 2011-2022: train + validation (CV)
TEST_START = "2023-01-01"      # held-out test: 2023-01-03 .. SAMPLE_END
# Frozen end of the reported sample (last HistData month available when the
# results were produced). Re-running `make data` later must not move it.
SAMPLE_END = "2026-11-13"

# Label source. ^GSPC's Yahoo "Open" equals the prior close on 9-26% of days in
# 2011-2013 (stale open print), which would corrupt open-to-close labels.
# SPY's open is the actual opening auction print, so labels come from SPY.
LABEL_TICKER = "SPY"

# name -> (ticker, region, open_is_reliable)
MARKETS = {
    "nikkei":   ("^N225",     "asia",   True),
    "hangseng": ("^HSI",      "asia",   True),
    "shanghai": ("000001.SS", "asia",   True),
    "dax":      ("^GDAXI",    "europe", True),
    "cac":      ("^FCHI",     "europe", True),
    # Yahoo's ^FTSE Open equals the previous close on ~95% of days, so no
    # reliable FTSE open exists in free daily data: FTSE is used lagged only.
    "ftse":     ("^FTSE",     "europe", False),
}
AUX_TICKERS = {"spy": "SPY", "gspc": "^GSPC", "vix": "^VIX",
               "stoxx50": "^STOXX50E"}  # stoxx50: intraday experiment only

# Hourly data for the supplementary "Europe at 9:00 ET" experiment.
# Yahoo only serves ~730 days of hourly history, so we snapshot it.
INTRADAY_TICKERS = {"dax": "^GDAXI", "cac": "^FCHI", "ftse": "^FTSE",
                    "stoxx50": "^STOXX50E"}

SEED = 441
