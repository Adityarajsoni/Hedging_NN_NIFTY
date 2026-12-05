"""
Experiment configuration for the NIFTY 50 options dataset (NSE bhavcopy).
Adapted from OptionMetrics/setup.py of Ruf & Wang (2021).
Every notebook in this folder runs `%run setup.py` first.
"""
import os
import numpy as np
import pandas as pd

from pandas.tseries.offsets import BDay

# ---------------------------------------------------------------------------
# Paths: data lives next to the code by default (Hedging_NN_NIFTY/data/NIFTY/).
# Override with an environment variable if you keep it elsewhere:
#   export HEDGE_DATA_DIR=/path/to/data/NIFTY/
# ---------------------------------------------------------------------------
_HERE = (os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals()
         else os.getcwd())
DATA_DIR = os.environ.get(
    'HEDGE_DATA_DIR',
    os.path.join(os.path.dirname(_HERE), 'data', 'NIFTY', ''))
if not DATA_DIR.endswith(os.sep):
    DATA_DIR += os.sep
RAW_DIR = DATA_DIR + 'RawData/'
BHAV_DIR = RAW_DIR + 'fo_bhavcopy/'
INDEX_FILE = RAW_DIR + 'nifty_index.csv'      # optional: Date, Close
RATES_DIR = RAW_DIR + 'rates/'                 # optional: see library/nse.load_rates
os.makedirs(DATA_DIR, exist_ok=True)

RANDOM_SEED = 600
SYMBOL = 'NIFTY'

# ---------------------------------------------------------------------------
# Market conventions (India)
# ---------------------------------------------------------------------------
TRADING_DAYS = 248.          # NSE trading days per year (paper: 253 for US)
CONST_RATE = 0.065           # flat rate used only if no rate files are found
MIN_VOLUME = 1               # contracts traded today (no bid/ask in bhavcopy)
MIN_PRICE = 0.05             # NSE tick size
DIVIDEND = 'parity'          # 'parity' (implied q from put-call parity) or 'zero'

# How to price the option at the END of the hedging period:
#   'traded' : only contracts that traded that day (default; like the paper's
#              Euro Stoxx tick data, which needs an actual trade)
#   'settle' : untraded contracts use NSE's settlement price (robustness check)
NEXT_PRICE = 'traded'

# Hedging periods in *trading days* (first entry) -- used by 1_Clean.
# The BDay offsets are only used to trim the last days of each window.
OFFSET_TRADING = {'1D': [1, '_1D'], '2D': [2, '_2D'], '5D': [5, '_5D']}
OFFSET_DICT = {
    '1D': [BDay(1), '_1D'],
    '2D': [BDay(2), '_2D'],
    '5D': [BDay(5), '_5D']
}

NORM_FACTOR = 100.

# Hedge period for notebooks 2-8
FREQ = '2D'
DT = int(FREQ[:-1]) / TRADING_DAYS

""" Remove samples whose option did not trade at the end of the period too
(only matters with NEXT_PRICE = 'settle'; with 'traded' they are already gone) """
REMOVE_TMR_ZERO_VOLUME = False

# ---------------------------------------------------------------------------
# Rolling windows (calendar days, as in the original code).
# Data: Jan 2023 - Oct 2026 (~1400 calendar days).
#   'paper' : 720/180/180, step 180 (the paper's 3-year windows) -> only 2 windows
#   'short' : 360/90/90,   step 90  (same 4:1:1 ratio)           -> ~9 windows
#   'single': one split 4:1:1 over the whole sample
# ---------------------------------------------------------------------------
WINDOW_SCHEME = 'short'

DATE_BEGIN = pd.Timestamp('2023-01-01')
DATE_END = pd.Timestamp('2026-10-31')

if WINDOW_SCHEME == 'paper':
    span_train, span_val, span_test, date_window = '720D', '180D', '180D', '180D'
elif WINDOW_SCHEME == 'short':
    span_train, span_val, span_test, date_window = '360D', '90D', '90D', '90D'
elif WINDOW_SCHEME == 'single':
    _n = (DATE_END - DATE_BEGIN).days
    _u = _n // 6
    span_train, span_val, span_test = f'{4 * _u}D', f'{_u}D', f'{_u}D'
    date_window = f'{_u}D'
else:
    raise ValueError(WINDOW_SCHEME)

SPAN_TRAIN = pd.Timedelta(span_train)
SPAN_VAL = pd.Timedelta(span_val)
SPAN_TEST = pd.Timedelta(span_test)
DATE_WINDOW = pd.Timedelta(date_window)

""" choose in-the-money or out-of-money, or both. """
HALF_MONEY = 'otm'
MIN_M, MAX_M = 0.8, 1.5      # calls: 0.8 <= M <= 1, puts: 1 <= M <= 1.5 (as in paper)

MIN_TAU_Days = 10             # paper's robustness check: 14 (calendar) -> set 10 trading days
MIN_TAU = MIN_TAU_Days / TRADING_DAYS

# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
OUTACT = 'linear'            # or 'normcdf'
#FEATURE_SET = 'normal_feature'
FEATURE_SET = 'delta_vega'
# FEATURE_SET = 'delta_vega_vanna'

EPOCHS = 200                 # the original notebooks had 2 (debug value) -- use 200
BATCH_SIZE = 64              # paper/original value; 256 trains ~3-4x faster
EARLY_STOP_PATIENCE = None   # None = train all epochs (paper); e.g. 20 to stop early
NUM_PERIOD_END = 4           # windows used for hyper-parameter tuning (3_Tune_Hypers)
PERMUTE = False              # used by 8_Bucket_Moneyness (missing from the authors' setup)
NUM_REPEATS = 1

res_dir = (f'{DATA_DIR}Result/FREQ={FREQ}_HALFMONEY={HALF_MONEY}_MINM={MIN_M}_MAXM={MAX_M}'
           f'_MINTAU={MIN_TAU_Days}_NEXT={NEXT_PRICE}_WINDOW={date_window}'
           f'_KickTmrZeroVolume={REMOVE_TMR_ZERO_VOLUME}/')
