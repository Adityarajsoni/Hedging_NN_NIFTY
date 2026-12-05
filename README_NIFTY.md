# HedgeNet on NIFTY 50 options (NSE bhavcopy)

Adaptation of Ruf & Wang, *Hedging with Linear Regressions and Neural Networks*
(JBES 2022, [original code](https://github.com/weiguanwang/Hedging_Neural_Networks))
from S&P 500 / OptionMetrics data to **NIFTY 50 index options from NSE end-of-day bhavcopies**,
Jan 2023 – Oct 2026.

The original `OptionMetrics/`, `Euroxx/` and `Simulation/` folders are kept for reference.
Our work is in `NIFTY/` and `library/nse.py`.

## Folder structure

```
Hedging_NN_NIFTY/
├── library/
│   ├── nse.py              NEW  bhavcopy parsers (old + UDiFF), calendar, rates,
│   │                            parity forward / dividend yield, IV, Greeks, cleaning pipeline
│   ├── network.py          MOD  Keras 2.2 / TF 1.13 -> Keras 3 / TF 2.x
│   ├── regression_aux.py   MOD  pandas 2/3 group names and Series dtypes
│   ├── common.py           MOD  DataFrame.append -> concat, np.float -> float
│   ├── plot.py             MOD  qcut duplicates (weekly options have discrete tau)
│   └── (others unchanged)
├── NIFTY/
│   ├── 0_Download.py       NEW  run on your laptop: downloads all bhavcopies (+ index closes)
│   ├── setup.py            NEW  all experiment settings
│   ├── set_config.py       NEW  change settings from the terminal
│   ├── summary.py          NEW  print the results table for the current settings
│   ├── 1_Clean.ipynb       NEW  raw bhavcopy -> CleanData/processed.csv
│   ├── Load_Clean_aux.py   NEW  loads processed.csv, builds rolling windows
│   └── 2_ ... 8_*.ipynb    MOD  copied from OptionMetrics/, small fixes (see below)
├── data/NIFTY/             (created by you; not in git)
│   ├── RawData/fo_bhavcopy/YYYY/*.csv
│   ├── RawData/nifty_index.csv          optional, recommended
│   ├── RawData/rates/*.csv              optional
│   ├── CleanData/processed.csv, spot.csv
│   └── Result/...
├── requirements.txt
├── RUN_GUIDE.md            step-by-step guide with all commands
└── README_NIFTY.md
```

## How to run

**Full step-by-step instructions with every terminal command: [`RUN_GUIDE.md`](RUN_GUIDE.md).**
Short version:

```bash
pip install -r requirements.txt

# 1. Download data on your own computer (NSE blocks cloud servers). Re-run if interrupted.
cd NIFTY
python 0_Download.py --start 2023-01-01 --end 2026-10-31 --out ../data/NIFTY/RawData --index

# 2. Run the notebooks in order from inside NIFTY/
#    1_Clean -> 2_Regressions_Generate -> (3_Tune_Hypers) -> 4_Network
#    -> 5_Diagnostic -> 6_Local_Dia_And_Plots -> 7_Analysis -> 8_Bucket_Moneyness
```

To produce both 1-day and 2-day results (Tables 2/3 of the paper), run notebooks 2 and 4 once with
`FREQ = '1D'` and once with `FREQ = '2D'` in `setup.py`; notebook 5 then builds the tables from both.
For the three ANN feature sets, run notebook 4 with each `FEATURE_SET`.

## Input files

| File | Content | Source |
|---|---|---|
| `fo_bhavcopy/**` | daily F&O bhavcopy, old format (≤ 05-Jul-2024) and UDiFF (≥ 08-Jul-2024) | `0_Download.py` |
| `nifty_index.csv` | `date, close` of NIFTY 50 | `0_Download.py --index`, or niftyindices.com |
| `rates/mibor_overnight.csv` | date, overnight MIBOR in % | FBIL |
| `rates/tbill_91d.csv`, `tbill_182d.csv`, `tbill_364d.csv` | date, T-bill yield in % | FBIL / RBI DBIE |

Any CSV with a date column and one numeric column works (commas in numbers are fine).
Without rate files a flat `CONST_RATE` (6.5%) is used and a warning is printed.
Without `nifty_index.csv` the UDiFF files supply spot (`UndrlygPric`); for old-format days spot
is approximated from put-call parity and flagged.

## What differs from the paper / original code, and why

| Topic | S&P 500 (paper) | NIFTY (here) |
|---|---|---|
| Option price | (bid + ask) / 2 | trade-based close; only contracts with volume > 0 |
| Price at end of period | quote (even if untraded) | `NEXT_PRICE='traded'`: must trade; `'settle'`: NSE settlement price if untraded (robustness) |
| Implied vol, Greeks | OptionMetrics (+ own fill-in) | all computed ourselves (vectorised) |
| Dividends | ignored | implied q from put-call parity per (date, expiry) = Black-76 on the parity forward |
| Rates | ≈ 0 | MIBOR overnight + T-bill curve (≈ 6–7%, not negligible) |
| One-period return | exp(r · 1/253) | exp(r · calendar days / 365): weekends and holidays accrue |
| Calendar | pandas BDay (README known issue #1) | actual bhavcopy dates; "1D" = next trading day |
| τ | business days / 253 | NSE trading days / 248 |
| Rolling windows | 720/180/180 days, 14 windows | `WINDOW_SCHEME` in setup: `'paper'` (2 windows), `'short'` 360/90/90 (~9), `'single'` |

## Fixes to bugs in the original code
* `epochs` was left at `2` (debug value) in notebooks 3 and 4 → now `EPOCHS = 200` from setup.
* `3_Tune_Hypers`: validation scores were reset inside the loop, so only the last window was used.
* `8_Bucket_Moneyness` used an undefined `PERMUTE`.
* NumPy ≥ 1.24 / pandas ≥ 2 incompatibilities (`np.float`, `DataFrame.append`, group names).
* `tf.distributions` (removed in TF 2) → erf-based normal CDF for the `normcdf` output.

## Known limitations
* Bhavcopy closes of thinly traded contracts can be stale relative to the 15:30 index close.
  The volume filters and the `NEXT_PRICE` / `REMOVE_TMR_ZERO_VOLUME` robustness checks
  (paper Section 6) address this; report both.
* With HedgeNet's put mapping δ_put = δ_call − 1, puts carry a tiny inconsistency when q ≠ 0
  (the exact relation is δ_call − e^{−qτ}); qτ is ~0.1% so the effect is negligible.
* Fixed after the first full run: ISO dates in `nifty_index.csv` were read day-first
  (day/month swapped); revised bhavcopies stored in zip sub-folders crashed the download.
* `0_Download.py` could not be tested against NSE from our build environment; its parsing
  and filtering were tested on real downloaded files.
