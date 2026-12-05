"""
Print the hedging-error table for the current settings in setup.py.

    python summary.py

Shows, for every model in the current results folder (regressions and HedgeNet):
MSHE for calls / puts / all, the % change versus Black-Scholes (paper Table 2
format: negative = better than BS), and the fitted coefficients per window.
"""
import glob
import os

import pandas as pd

import setup

res = setup.res_dir
print('Results folder:', res)
# final results only (notebook 3's tuning runs live in deeper sub-folders)
files = sorted(glob.glob(res + 'Regression/*/pnl/pnl.csv')
               + glob.glob(res + 'Network/*/pnl/pnl.csv'))
print('pnl files found:', len(files))
if not files:
    raise SystemExit('No pnl.csv found - run notebook 2 (and 4) with these settings first.')

rows = {}
for f in files:
    parts = os.path.normpath(f).split(os.sep)
    name = ('NN_' if 'Network' in parts else '') + parts[-3]
    p = pd.read_csv(f, index_col=0)
    if 'testperiod' in p:
        p = p[p['testperiod'].notna()]
    sq = p['PNL'] ** 2            # PNL is already normalised to S0 = 100
    rows[name] = {'call': sq[p.cp_int == 0].mean(), 'put': sq[p.cp_int == 1].mean(),
                  'all': sq.mean(), 'n': len(p)}

t = pd.DataFrame(rows).T
if 'BS_Benchmark' not in t.index:
    raise SystemExit('BS_Benchmark missing - notebook 2 did not finish; run it again fully.')
bs = t.loc['BS_Benchmark', ['call', 'put', 'all']]
rel = ((t[['call', 'put', 'all']] - bs) / bs * 100).round(1).add_suffix(' vs BS %')
print(pd.concat([t[['call', 'put', 'all']].round(4), rel, t['n']], axis=1)
        .sort_values('all vs BS %').to_string())

if sum('Network' not in f for f in files) < 17:
    print(f'\nWARNING: only {len(files)} result files (17 regressions expected). '
          'Notebook 2 was probably interrupted - run it again fully.')

for m in ['Delta_only', 'Delta_Vega_Vanna']:
    hits = glob.glob(res + f'Regression/{m}/coef.csv')
    if hits:
        print(f'\n{m} coefficients per window (0 = calls, 1 = puts):')
        print(pd.read_csv(hits[0], header=[0, 1], index_col=0).round(3).to_string())
