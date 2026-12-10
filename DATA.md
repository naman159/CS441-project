# Data card

Everything here was collected and assembled by the team from public market
data. **No ML benchmark or pre-built dataset is used.** We defined the
prediction targets, the time alignment and the train/test split ourselves.

## Sources

| Source | Instruments | Granularity | Period used | Licence / access |
|---|---|---|---|---|
| Yahoo Finance via `yfinance` | SPY, ^VIX, ^N225, ^HSI, 000001.SS, ^GDAXI, ^FCHI, ^FTSE (plus ^GSPC, ^STOXX50E for checks) | daily OHLC | 2008-01 → 2026-11-13 (2008–10 only for look-back features) | free, public |
| HistData.com | index CFDs: DAX, CAC 40, FTSE 100, S&P 500, Nikkei 225 (Euro Stoxx 50, Hang Seng for validation) | 1-minute bars | 2010-11-15 → 2026-11-13 | free, **no redistribution**; raw files are not committed |
| Yahoo Finance via `yfinance` | ^GDAXI, ^FCHI, ^FTSE, ^STOXX50E cash indices | hourly | 2024-01 → 2026-11 | free; used only as an independent cross-check |

## What is in the repo (`data/`)

| Path | Contents |
|---|---|
| `data/raw/*.csv` | Cached Yahoo daily bars, one file per ticker |
| `data/histdata_snap/*.csv` | Daily snapshots derived from the minute bars: `p_pre` (level by 09:25 ET), `p_us_cls` (by 16:00 ET), `p_eu_cls` (at the European cash close) |
| `data/intraday/*.csv` | Yahoo hourly cash-index bars for the cross-check |
| `data/dataset.parquet` | The modelling table: one row per U.S. trading day, 42 columns (features, `y`, `target_ret`, `spy_gap`) |

Rebuild everything from scratch with `make data` (about 10 min and about
250 MB of raw minute files in the git-ignored `data/histdata_raw/`). The
reported sample is frozen at `SAMPLE_END = 2026-11-13` in `src/config.py`, so a
later rebuild that downloads newer months does not change the published
numbers.

## Unit of observation and labels

* One row per U.S. trading day *T*, 2011-01-03 → 2026-11-13 (3,991 days).
* Every feature is observable **before 09:30 ET on T**:
  * Asian cash returns on T;
  * European open gaps on T;
  * European index levels at 09:25 ET from the minute data;
  * prior-day U.S. returns, realized volatility and VIX.
* Labels, all from SPY's actual opening and closing prints:
  * `y = 1` if SPY closes above its open (Task 1);
  * `spy_gap` = log(open_T / close_T−1) (Task 2);
  * log(high/low) (Task 3).

## Splits

| Split | Dates | Days | Use |
|---|---|---|---|
| Train + validation | 2011-01-03 → 2022-12-30 | 3,020 | Fitting, plus expanding-window CV for hyper-parameters |
| Held-out test | 2023-01-03 → 2026-11-13 | 971 | Scored once |
| Walk-forward | refit each January, 2015 → 2026 | — | Stability across regimes |

## Curation and known defects (all fixed; see `README.md`)

1. **Wrong timezone in HistData's documentation.** The documentation says fixed
   EST, but the files are in New York time with daylight saving.
2. **DAX CFD scale change.** From 2020-06-15 to 2023-12-01 the DAX CFD is quoted
   at about 0.27× the index. It is rescaled, and the days next to each switch
   are blanked.
3. **Stale `^GSPC` opens in 2011–13.** Labels use SPY instead.
4. **Fake `^FTSE` opens.** FTSE's pre-open level comes from the minute data.
5. **Half-day sessions and feed gaps.** Snapshots use bounded as-of lookups;
   a missing value sets a `*_missing` flag.

Validation tables: `results/histdata_validation.csv`, `results/data_audit.csv`.
Leakage tests: `tests/test_leakage.py` (13 tests).
