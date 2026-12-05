"""
Load CleanData/processed.csv (written by 1_Clean.ipynb) and prepare it for
regressions / HedgeNet. Adapted from OptionMetrics/Load_Clean_aux.py:
* IV and Greeks are always our own (bhavcopy has none) -> no FEED_MISSING step.
* on_ret uses the actual calendar days of each hedging period (weekends and
  NSE holidays accrue interest), instead of a constant DT.
"""
import pandas as pd
import numpy as np

import sys
import os
# Append the library path to PYTHONPATH, so library can be imported.
sys.path.append(os.path.dirname(os.getcwd()))
from library import common as cm
from library import loader_aux as laux

import setup

file_dir = setup.DATA_DIR + 'CleanData/'
file_path = f'{file_dir}processed.csv'

df = pd.read_csv(file_path, index_col=0)
for c in ['date', 'exdate'] + [c for c in df.columns if c.startswith('date_')]:
    df[c] = pd.to_datetime(df[c])
df['cp_flag'] = df['cp_flag'].astype('category')
df = df.reset_index(drop=True)
ori_size = df.shape[0]

key = setup.OFFSET_DICT[setup.FREQ][1]
# one-period risk-free return over the real number of calendar days
df['on_ret'] = np.exp(df['short_rate'] * df[f'cdays{key}'] / 365.)

"""
Select the hedging period and rename its columns to S1, V1, ...
"""
for k, v in setup.OFFSET_DICT.items():
    if k != setup.FREQ:
        for c in [f'date{v[1]}', f'cdays{v[1]}']:
            if c in df.columns:
                del df[c]
laux.remove_cols_rename(df, setup.OFFSET_DICT, setup.FREQ, future_volume=True)

if setup.REMOVE_TMR_ZERO_VOLUME:
    bl = df['volume1'] >= 1
    cm.print_removal(df.shape[0], sum(bl), ori_size, 'We remove samples for which tomorrow volume is zero')
    df = df.loc[bl]

bl = df['V1'].notna() & df['S1'].notna()
cm.print_removal(df.shape[0], sum(bl), ori_size, 'We remove samples when the next price is not available')
df = df.loc[bl]

bl = (df['implvol0'] <= 1.) & (df['implvol0'] >= 0.01)
cm.print_removal(df.shape[0], sum(bl), ori_size, 'We remove unreasonable implvol0')
df = df.loc[bl]

bl = df['tau0'] > setup.MIN_TAU
cm.print_removal(df.shape[0], sum(bl), ori_size,
                 f'We remove samples that have time to maturity less than {setup.MIN_TAU_Days} day')
df = df.loc[bl]

assert df['delta_bs'].isna().sum() < 0.5

df = laux.choose_half_shrink_moneyness(df, ori_size, setup.HALF_MONEY, setup.MIN_M, setup.MAX_M)
df = laux.make_features(df)

"""
Rolling window
"""
df, df_dates = laux.rolling_window(
    df,
    date_begin=setup.DATE_BEGIN,
    span_train=setup.SPAN_TRAIN,
    span_val=setup.SPAN_VAL,
    span_test=setup.SPAN_TEST,
    date_window=setup.DATE_WINDOW,
    date_end=setup.DATE_END,
    offset=setup.OFFSET_DICT[setup.FREQ][0]
)
