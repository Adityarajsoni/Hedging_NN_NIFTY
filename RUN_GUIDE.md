# HedgeNet on NIFTY 50 options: complete run guide

This guide takes you from the zip file to every result of the project, with the exact
terminal commands (Windows PowerShell). It replicates Ruf & Wang, *Hedging with Linear
Regressions and Neural Networks* (JBES 2022) on NIFTY 50 index options from NSE
end-of-day bhavcopies, January 2023 to October 2026.

For what was changed from the authors' code and why, see `README_NIFTY.md`.

---

## Overview

| Step | What | Time | Output |
|---|---|---|---|
| 1 | Set up Python environment | 10 min | `.venv` |
| 2 | Download NSE data | 1-2 h (unattended) | `data/NIFTY/RawData/` |
| 3 | Clean data (notebook 1) | 5 min | `CleanData/processed.csv` |
| 4 | Regressions, 1-day hedge (notebook 2) | 5 min | Table 2, 1D column |
| 5 | Regressions, 2-day hedge (notebook 2) | 5 min | Table 2, 2D column |
| 6 | Robustness: drop near-expiry options | 5 min | robustness table |
| 7 | HedgeNet, 2-day and 1-day (notebook 4) | 1-4 h each | ANN rows of Table 2 |
| 8 | Summary tables (notebook 5) | 1 min | `call_mse.csv`, `put_mse.csv`, `call_and_put_mse.csv` |
| 9 | Confidence intervals and plots (notebook 6) | 2 min | CI table, per-window plots |
| 10 | Optional extras | - | leakage check, notebooks 7-8 |
| 11 | Write the report | - | - |

**Every command below is run from inside the `NIFTY` folder with the venv active**
(your prompt starts with `(.venv)`), unless it says otherwise.

---

## Step 1: Set up the environment

**1.1 Unzip outside OneDrive.** OneDrive tries to sync the thousands of files in the
virtual environment, which makes installs slow and causes "file in use" errors. Use for
example `C:\Projects\Hedging_NN_NIFTY`. If you must stay in OneDrive, pause syncing first.

**1.2 Create the virtual environment.** Python 3.10 to 3.13 works (TensorFlow does not
support 3.14 yet). Check with `python --version`.

```powershell
cd C:\Projects\Hedging_NN_NIFTY
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name hedgenet --display-name "HedgeNet (venv)"
```

If PowerShell refuses to run `Activate.ps1`, run this once and try again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**1.3 Check the install:**
```powershell
python -c "import tensorflow as tf, keras, pandas; print(tf.__version__, keras.__version__, pandas.__version__)"
```

**Every time you open a new terminal** later, activate the venv again:
```powershell
cd C:\Projects\Hedging_NN_NIFTY
.venv\Scripts\Activate.ps1
cd NIFTY
```

---

## Step 2: Download the data

NSE blocks cloud servers, so this runs on your own computer.

```powershell
cd NIFTY
python 0_Download.py --start 2023-01-01 --end 2026-10-31 --out ../data/NIFTY/RawData --index
```

- Up to 05-Jul-2024 it downloads the old bhavcopy format, afterwards the UDiFF format.
- Only NIFTY rows are kept (about 250 MB in total).
- `--index` also builds `nifty_index.csv` (NIFTY 50 daily close). This is needed because
  the old format has no spot price.
- **If it stops or some days fail, run the same command again.** Days already
  downloaded are skipped.

**Check the download is complete:**
```powershell
python -c "import pandas as pd; l=pd.read_csv('../data/NIFTY/RawData/download_log.csv'); print(l.status.value_counts()); print(l[~l.status.isin(['ok','exists'])].date.tolist())"
```
Expected: `ok` + `exists` = 943, and 57 `no_file` days, all of them NSE holidays.
The index step should end with `Saved 943 NIFTY 50 closes`.

**Optional: interest rates.** Without rate files a flat 6.5% is used, which barely
affects the hedging results. For exact rates, put these in `data/NIFTY/RawData/rates/`,
each with a date column and a rate column in percent:
`mibor_overnight.csv` (FBIL), `tbill_91d.csv`, `tbill_182d.csv`, `tbill_364d.csv`
(FBIL or RBI DBIE). Then redo step 3.

---

## How to run a notebook, and how to change settings

**Run a notebook from the terminal** (recommended; always starts fresh, so settings
changes are always picked up):
```powershell
jupyter nbconvert --to notebook --execute --inplace 2_Regressions_Generate.ipynb --ExecutePreprocessor.timeout=-1
```
The notebook is saved with its outputs, so you can open it in VS Code or Jupyter
afterwards to see tables and plots.

Alternatively, in Jupyter or VS Code: open the notebook, choose the **HedgeNet (venv)**
kernel and use **Restart & Run All**. Plain "Run All" without a restart keeps old
settings in memory.

**Change settings with `set_config.py`** (do not edit `setup.py` by hand; copies of it
exist in the data folders and are easy to confuse with the real one):
```powershell
python set_config.py                         # show current settings
python set_config.py FREQ=2D                 # change one
python set_config.py FREQ=1D MIN_TAU_Days=0  # change several
```

**Never interrupt notebook 2.** It deletes its results folder at the start and rewrites
it model by model; an interrupted run leaves the folder half empty. If that happens,
run it again fully. `summary.py` warns you when results are incomplete.

**See the results of the current settings at any time:**
```powershell
python summary.py
```
It prints the hedging error (MSHE) of every model for calls, puts and all options, the
% change against Black-Scholes (negative = better), and the regression coefficients per
window.

---

## Step 3: Clean the data

```powershell
python set_config.py FREQ=1D MIN_TAU_Days=0
jupyter nbconvert --to notebook --execute --inplace 1_Clean.ipynb --ExecutePreprocessor.timeout=-1
```

Open `1_Clean.ipynb` and check the printed lines. Expected values (from our run):

| Line | Expected |
|---|---|
| `Read ... files, ... trading days` | 943 files, 943 trading days |
| `Inferred non-trading weekdays per year` | 12 to 17 per year |
| `Check index_file vs UndrlygPric` | median and max diff about 0% |
| `Spot source counts` | `{'index_file': 943}` |
| `Spot check vs near-expiry parity forward` | median about 0.06%, days > 1%: 0 |
| `Samples stored` | about 750,000 |

---

## Step 4: Regressions, 1-day hedging period

```powershell
python set_config.py FREQ=1D MIN_TAU_Days=0
jupyter nbconvert --to notebook --execute --inplace 2_Regressions_Generate.ipynb --ExecutePreprocessor.timeout=-1
python summary.py
```
Check: `pnl files found: 17`.

## Step 5: Regressions, 2-day hedging period

```powershell
python set_config.py FREQ=2D
jupyter nbconvert --to notebook --execute --inplace 2_Regressions_Generate.ipynb --ExecutePreprocessor.timeout=-1
python summary.py
```

## Step 6: Robustness check, drop options close to expiry

The paper's check (Section 5): remove options with less than about two weeks to expiry
(10 NSE trading days).

```powershell
python set_config.py FREQ=2D MIN_TAU_Days=10
jupyter nbconvert --to notebook --execute --inplace 2_Regressions_Generate.ipynb --ExecutePreprocessor.timeout=-1
python summary.py
python set_config.py MIN_TAU_Days=0
```
The last line resets the setting; steps 7 to 9 use `MIN_TAU_Days=0`.

---

## Step 7: HedgeNet (the neural network)

One run per hedging period. Each writes into the same results folder as the regressions.

```powershell
python set_config.py FREQ=2D MIN_TAU_Days=0 FEATURE_SET=delta_vega
jupyter nbconvert --to notebook --execute --inplace 4_Network.ipynb --ExecutePreprocessor.timeout=-1
python summary.py

python set_config.py FREQ=1D
jupyter nbconvert --to notebook --execute --inplace 4_Network.ipynb --ExecutePreprocessor.timeout=-1
python summary.py
```
In `summary.py` the network appears as `NN_Delta_Vega`.

**Run time.** With the paper's settings (200 epochs, batch size 64) one run trains a
network in each of the ~10 windows and can take a few hours on a laptop CPU. Leave it
running. To make it much faster, at a small cost in faithfulness to the paper:
```powershell
python set_config.py BATCH_SIZE=256 EARLY_STOP_PATIENCE=20
```
Mention in the report if you use this. Reset with
`python set_config.py BATCH_SIZE=64 EARLY_STOP_PATIENCE=None`.

**Other feature sets (optional).** The paper also uses `normal_feature` (moneyness and
total implied vol) and `delta_vega_vanna`:
```powershell
python set_config.py FEATURE_SET=delta_vega_vanna
```
then run notebook 4 again. The paper finds they do not change the conclusion.

---

## Step 8: Summary tables (notebook 5)

Needs the 1D and 2D results with the same settings (`MIN_TAU_Days=0`).

```powershell
python set_config.py FREQ=2D MIN_TAU_Days=0
jupyter nbconvert --to notebook --execute --inplace 5_Diagnostic.ipynb --ExecutePreprocessor.timeout=-1
```
Writes `call_mse.csv`, `put_mse.csv` and `call_and_put_mse.csv` to `data/NIFTY/Result/`:
MSHE (x100) and % change vs Black-Scholes for every model, 1D and 2D side by side.
These are the report's main tables.

## Step 9: Confidence intervals and plots (notebook 6)

Needs HedgeNet results for the current `FREQ` (step 7).

```powershell
python set_config.py FREQ=2D
jupyter nbconvert --to notebook --execute --inplace 6_Local_Dia_And_Plots.ipynb --ExecutePreprocessor.timeout=-1
```
Open the notebook for: MSHE per test window (paper Figure 4), regression coefficients
per window (paper Figure 5), and the confidence-interval table comparing pairs of
methods (paper Section 5.3). Repeat with `FREQ=1D` for the 1-day versions.

---

## Step 10: Optional extras

**Information-leakage check (paper Section 6).** By default an option must trade at the
end of the hedging period (`NEXT_PRICE='traded'`). The check uses NSE's settlement price
when it did not trade. This needs a new clean dataset, so back up the old one first:
```powershell
Copy-Item ..\data\NIFTY\CleanData ..\data\NIFTY\CleanData_traded -Recurse
python set_config.py NEXT_PRICE=settle FREQ=1D
jupyter nbconvert --to notebook --execute --inplace 1_Clean.ipynb --ExecutePreprocessor.timeout=-1
jupyter nbconvert --to notebook --execute --inplace 2_Regressions_Generate.ipynb --ExecutePreprocessor.timeout=-1
python summary.py
```
Results go to separate `..._NEXT=settle_...` folders. Afterwards switch back and restore
the original clean data:
```powershell
python set_config.py NEXT_PRICE=traded
Remove-Item ..\data\NIFTY\CleanData -Recurse
Rename-Item ..\data\NIFTY\CleanData_traded CleanData
```

**Data analysis plots:** `7_Analysis_of_(Semi-)CleanData.ipynb`.
**Moneyness buckets:** `8_Bucket_Moneyness.ipynb` (ATM vs OTM separately).
**Hyper-parameter tuning:** `3_Tune_Hypers.ipynb` (slow; the paper's values are already set).
Run them with the same `jupyter nbconvert` command.

---

## Step 11: The report

Suggested structure, mirroring the paper:
1. Introduction and the hedging problem (paper Section 1).
2. Data: NSE bhavcopy, cleaning steps and counts from notebook 1 (`README_NIFTY.md`
   lists every difference from the S&P 500 setup: no bid/ask, dividends from put-call
   parity, Indian rates, NSE calendar).
3. Methods: Black-Scholes delta, the regression models, HedgeNet.
4. Results: tables from step 8, robustness from step 6, figures and confidence
   intervals from step 9.
5. Discussion: where NIFTY agrees with the paper and where it does not.
6. Limitations: closing prices instead of quotes, flat rate (if no rate files), shorter
   sample (3.8 years, 360-day training windows).

**Reference results from our runs** (regressions, % change of MSHE vs Black-Scholes):

| Setting | Calls (best) | Puts (best regression) | All (best) |
|---|---|---|---|
| 1D | -15.9% | +3.5% | -7.2% (fixed 0.9/1.1 rule: -10.0%) |
| 2D | -17.9% | +0.4% | -9.8% |
| 2D, tau >= 10 days | -20.5% | +0.2% | -12.1% |

Leverage effect: fitted Delta coefficient below 1 for calls and above 1 for puts in
almost every window, as in the paper.

---

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `No suitable Python runtime found` | Use your installed Python: `python -m venv .venv` |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Download shows `failed` or `blocked_html` | NSE rate-limited you; run the same command again later |
| `summary.py` shows settings you did not expect | Run `python set_config.py` to see what `setup.py` really contains |
| Results identical after changing a setting | The notebook kept old settings in memory; use the `jupyter nbconvert` command or Restart & Run All |
| `pnl files found` below 17 or blank rows in notebook 5 tables | Notebook 2 was interrupted; run it again fully |
| Notebook 6: `FileNotFoundError ... Network/Delta_Vega` | Run HedgeNet (step 7) for that `FREQ` first |
| Notebook 5: missing 1D or 2D column | Run notebook 2 for both `FREQ=1D` and `FREQ=2D` with the same other settings |
| Very slow HedgeNet | Use `BATCH_SIZE=256 EARLY_STOP_PATIENCE=20` (step 7) |
