"""
NSE bhavcopy utilities for NIFTY index options.

This module turns raw NSE F&O bhavcopy files (old format up to 05-Jul-2024 and
UDiFF format from 08-Jul-2024) into the same `CleanData/processed.csv` layout
that the original Ruf & Wang OptionMetrics pipeline produces, so that the
notebooks 2-8 (regressions, HedgeNet, diagnostics) run unchanged.

Main differences to the S&P 500 / OptionMetrics pipeline
-------------------------------------------------------
* Prices: bhavcopy has no bid/ask, only trade-based CLOSE. We use the close of
  contracts that actually traded (volume > 0). Untraded contracts carry a stale
  close and are never used as V0.
* Calendar: the set of bhavcopy dates *is* the trading calendar. "1D" means the
  next trading day in the data, not pandas' BDay (avoids the README's known
  issue #1, which is much worse with NSE holidays).
* Time to maturity: NSE trading days / TRADING_DAYS.
* Dividends: NIFTY pays dividends, so for each (date, expiry) we back out the
  forward F from put-call parity and the implied dividend yield
  q = r - ln(F/S)/tau. Pricing with (S, q) is then identical to Black-76 on F.
* Rates: Indian rates are not negligible. Overnight MIBOR gives `short_rate`,
  T-bill yields give the curve to expiry. If files are missing a constant rate
  is used (with a warning).
"""
import glob
import io
import os
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------------------------------------------------------------------------
# 1. Reading raw bhavcopy files (both formats) into one schema
# ---------------------------------------------------------------------------

UNIFIED_COLS = ['date', 'exdate', 'instr', 'K', 'cp', 'close', 'settle',
                'volume', 'oi', 'und', 'fmt']


def _read_csv_any(path):
    """Read a .csv or a .zip that contains a single csv."""
    if path.lower().endswith('.zip'):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith('.csv')]
            if not names:
                raise ValueError(f'No csv inside {path}')
            with zf.open(names[0]) as fh:
                return pd.read_csv(io.BytesIO(fh.read()), low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _parse_old(df, symbol):
    """Old format: fo02JAN2023bhav.csv (discontinued 08-Jul-2024)."""
    df = df.copy()
    for c in ['INSTRUMENT', 'SYMBOL', 'OPTION_TYP']:
        df[c] = df[c].astype(str).str.strip()
    df = df[(df['SYMBOL'] == symbol) & df['INSTRUMENT'].isin(['OPTIDX', 'FUTIDX'])]
    out = pd.DataFrame({
        'date': pd.to_datetime(df['TIMESTAMP'].str.strip(), format='%d-%b-%Y'),
        'exdate': pd.to_datetime(df['EXPIRY_DT'].str.strip(), format='%d-%b-%Y'),
        'instr': np.where(df['INSTRUMENT'] == 'OPTIDX', 'OPT', 'FUT'),
        'K': df['STRIKE_PR'].astype(float),
        'cp': df['OPTION_TYP'].map({'CE': 'C', 'PE': 'P'}).fillna(''),
        'close': df['CLOSE'].astype(float),
        'settle': df['SETTLE_PR'].astype(float),
        'volume': df['CONTRACTS'].astype(float),
        'oi': df['OPEN_INT'].astype(float),
        'und': np.nan,
    })
    out['fmt'] = 'old'
    return out


def _parse_udiff(df, symbol):
    """UDiFF format: BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv (from 08-Jul-2024)."""
    df = df.copy()
    df['TckrSymb'] = df['TckrSymb'].astype(str).str.strip()
    df = df[(df['TckrSymb'] == symbol) & df['FinInstrmTp'].isin(['IDO', 'IDF'])]
    # FininstrmActlXpryDt is the actual expiry (after holiday shifts).
    expiry = df['FininstrmActlXpryDt'].fillna(df['XpryDt'])
    out = pd.DataFrame({
        'date': pd.to_datetime(df['TradDt']),
        'exdate': pd.to_datetime(expiry),
        'instr': np.where(df['FinInstrmTp'] == 'IDO', 'OPT', 'FUT'),
        'K': pd.to_numeric(df['StrkPric'], errors='coerce'),
        'cp': df['OptnTp'].map({'CE': 'C', 'PE': 'P'}).fillna(''),
        'close': df['ClsPric'].astype(float),
        'settle': df['SttlmPric'].astype(float),
        'volume': df['TtlTradgVol'].astype(float),   # number of contracts
        'oi': df['OpnIntrst'].astype(float),
        'und': pd.to_numeric(df['UndrlygPric'], errors='coerce'),
    })
    out['fmt'] = 'udiff'
    return out


def read_bhavcopy(path, symbol='NIFTY'):
    """Read one bhavcopy file (either format) and keep `symbol` index options and futures."""
    df = _read_csv_any(path)
    df.columns = df.columns.str.strip()
    if 'TckrSymb' in df.columns:
        return _parse_udiff(df, symbol)
    if 'INSTRUMENT' in df.columns:
        return _parse_old(df, symbol)
    raise ValueError(f'Unrecognised bhavcopy format: {path}')


def load_raw(raw_dir, symbol='NIFTY', date_begin=None, date_end=None):
    """Read every csv/zip under raw_dir (recursively) and stack them."""
    files = sorted(
        glob.glob(os.path.join(raw_dir, '**', '*.csv'), recursive=True)
        + glob.glob(os.path.join(raw_dir, '**', '*.zip'), recursive=True))
    if not files:
        raise FileNotFoundError(f'No bhavcopy files found in {raw_dir}')
    parts = []
    for f in files:
        try:
            parts.append(read_bhavcopy(f, symbol))
        except Exception as e:  # keep going, report at the end
            print(f'  skipped {os.path.basename(f)}: {e}')
    df = pd.concat(parts, ignore_index=True)
    if date_begin is not None:
        df = df[df['date'] >= pd.Timestamp(date_begin)]
    if date_end is not None:
        df = df[df['date'] <= pd.Timestamp(date_end)]
    key = ['date', 'instr', 'exdate', 'K', 'cp']
    n0 = len(df)
    df = df.drop_duplicates(subset=key, keep='last').reset_index(drop=True)
    print(f'Read {len(files)} files, {df["date"].nunique()} trading days, '
          f'{len(df)} rows ({n0 - len(df)} duplicates dropped). '
          f'Formats: {df["fmt"].value_counts().to_dict()}')
    return df


# ---------------------------------------------------------------------------
# 2. Calendar and time to maturity
# ---------------------------------------------------------------------------

def trading_calendar(df):
    return pd.DatetimeIndex(np.sort(df['date'].unique()))


def inferred_holidays(cal, extra_holidays=None, max_gap_weekdays=3):
    """
    Weekdays inside the data range without a bhavcopy are treated as holidays,
    but only inside short gaps (<= max_gap_weekdays missing weekdays in a row).
    Longer gaps are missing data, not holidays, and are reported.
    """
    all_bd = pd.bdate_range(cal.min(), cal.max())
    missing = all_bd.difference(cal)
    hol, long_gaps = [], []
    if len(missing):
        pos = all_bd.get_indexer(missing)
        runs = np.split(missing, np.where(np.diff(pos) != 1)[0] + 1)
        for run in runs:
            if len(run) <= max_gap_weekdays:
                hol.extend(run)
            else:
                long_gaps.append((run[0].date(), run[-1].date(), len(run)))
    if long_gaps:
        print(f'NOTE: {len(long_gaps)} gap(s) longer than {max_gap_weekdays} weekdays treated '
              f'as missing data, not holidays: {long_gaps[:5]}{" ..." if len(long_gaps) > 5 else ""}')
    hol = pd.DatetimeIndex(hol)
    if extra_holidays is not None:
        hol = hol.union(pd.DatetimeIndex(extra_holidays))
    return hol


def time_to_maturity(dates, expiries, holidays, trading_days):
    """tau in years = NSE trading days from date (incl.) to expiry (excl.) / trading_days."""
    hol = np.array(pd.DatetimeIndex(holidays).values.astype('datetime64[D]'))
    n = np.busday_count(
        pd.DatetimeIndex(dates).values.astype('datetime64[D]'),
        pd.DatetimeIndex(expiries).values.astype('datetime64[D]'),
        holidays=hol)
    return n / trading_days


def next_date_map(cal, k):
    """Map each trading date to the trading date k steps later (NaT at the end)."""
    nxt = pd.Series(cal[k:].append(pd.DatetimeIndex([pd.NaT] * k)), index=cal)
    return nxt


# ---------------------------------------------------------------------------
# 3. Spot, rates, forwards and dividend yields
# ---------------------------------------------------------------------------

def _parse_dates(col):
    """
    ISO dates (2023-01-02) must NOT be parsed with dayfirst=True: dateutil then
    swaps day and month (-> 1 Feb). Use ISO when every value looks ISO,
    otherwise day-first (Indian sources: 02-01-2023, 02 Jan 2023).
    """
    col = col.astype(str).str.strip()
    if col.str.match(r'^\d{4}-\d{2}-\d{2}').all():
        return pd.to_datetime(col.str[:10], format='%Y-%m-%d')
    return pd.to_datetime(col, dayfirst=True, format='mixed')


def _read_two_col(path):
    """Read a csv with a date column and a numeric column (rate or price)."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    date_col = next(c for c in df.columns if 'date' in c.lower())
    num_cols = [c for c in df.columns if c != date_col]
    val_col = next((c for c in num_cols if c.lower() in
                    ('close', 'rate', 'yield', 'value', 'mibor')), num_cols[0])
    out = pd.DataFrame({
        'date': _parse_dates(df[date_col]),
        'value': pd.to_numeric(df[val_col].astype(str).str.replace(',', ''),
                               errors='coerce')})
    return out.dropna().drop_duplicates('date').set_index('date')['value'].sort_index()


def load_spot(df, index_file=None):
    """
    Daily NIFTY close, by priority:
    1. index_file (niftyindices.com historical data: Date, Close),
    2. UndrlygPric from UDiFF files,
    3. fallback: nearest-expiry put-call parity forward discounted (flagged).
    Returns a Series indexed by date and a Series with the source used.
    """
    cal = trading_calendar(df)
    spot = pd.Series(np.nan, index=cal)
    src = pd.Series('', index=cal)
    if index_file is not None and os.path.exists(index_file):
        s = _read_two_col(index_file).reindex(cal)
        spot[s.notna()] = s[s.notna()]
        src[s.notna()] = 'index_file'
    und = df.loc[df['und'].notna()].groupby('date')['und'].median().reindex(cal)
    both = spot.notna() & und.notna()
    if both.any():
        dev = (spot[both] / und[both] - 1).abs()
        print(f'Check index_file vs UndrlygPric on {both.sum()} common days: '
              f'median |diff| {dev.median():.4%}, max {dev.max():.4%}')
        if dev.max() > 0.005:
            bad = dev[dev > 0.005].sort_values(ascending=False)
            print('WARNING: index_file disagrees with UndrlygPric by > 0.5% on:')
            print(bad.head(10).to_string())
    fill = spot.isna() & und.notna()
    spot[fill] = und[fill]
    src[fill] = 'UndrlygPric'
    return spot, src


def load_rates(rates_dir, cal, const_rate=0.065):
    """
    Rate curve per trading date, as continuously compounded decimals, at tenors
    (in calendar days) 1, 91, 182, 364. Expected files in rates_dir (any subset):
        mibor_overnight.csv, tbill_91d.csv, tbill_182d.csv, tbill_364d.csv
    each with a date column and a rate column in percent per annum.
    Missing tenors are dropped; if nothing is found a flat `const_rate` is used.
    """
    files = {1: 'mibor_overnight.csv', 91: 'tbill_91d.csv',
             182: 'tbill_182d.csv', 364: 'tbill_364d.csv'}
    curve = {}
    for days, name in files.items():
        p = os.path.join(rates_dir, name) if rates_dir else ''
        if p and os.path.exists(p):
            s = _read_two_col(p) / 100.
            s = s.reindex(s.index.union(cal)).sort_index().ffill().bfill().reindex(cal)
            # simple (act/365) money-market rate -> continuous compounding
            curve[days] = np.log1p(s * days / 365.) * 365. / days
    if not curve:
        print(f'WARNING: no rate files found in {rates_dir}; using flat r = {const_rate:.2%}')
        curve = {1: pd.Series(const_rate, index=cal)}
    curve = pd.DataFrame(curve).sort_index(axis=1)
    print(f'Rate tenors available (days): {list(curve.columns)}')
    return curve


def rate_to_expiry(dates, cdays, curve):
    """Linear interpolation (flat outside) of the curve at cdays for each row."""
    tenors = curve.columns.values.astype(float)
    vals = curve.reindex(pd.DatetimeIndex(dates)).values
    if len(tenors) == 1:
        return vals[:, 0]
    # vectorised piecewise-linear interpolation
    x = np.clip(np.asarray(cdays, float), tenors[0], tenors[-1])
    j = np.clip(np.searchsorted(tenors, x, side='right') - 1, 0, len(tenors) - 2)
    t0, t1 = tenors[j], tenors[j + 1]
    rows = np.arange(len(x))
    w = (x - t0) / (t1 - t0)
    out = vals[rows, j] * (1 - w) + vals[rows, j + 1] * w
    return out


def parity_forward(opt, max_dist=0.02, n_strikes=3):
    """
    Put-call parity forward F = K + exp(r tau) (C - P) for each (date, exdate),
    using strikes within max_dist of spot where both call and put traded.
    Median over the n_strikes strikes with the smallest |C - P|.
    opt needs columns: date, exdate, K, cp, close, volume, S0, r, tau0.
    """
    traded = opt[(opt['volume'] > 0) & (opt['tau0'] > 0)]
    c = traded[traded['cp'] == 'C'].set_index(['date', 'exdate', 'K'])
    p = traded[traded['cp'] == 'P'].set_index(['date', 'exdate', 'K'])
    both = c[['close', 'S0', 'r', 'tau0']].join(p[['close']], rsuffix='_p', how='inner')
    both = both.reset_index()
    both = both[(both['K'] / both['S0'] - 1).abs() <= max_dist]
    both['F'] = both['K'] + np.exp(both['r'] * both['tau0']) * (both['close'] - both['close_p'])
    both['absdiff'] = (both['close'] - both['close_p']).abs()
    both = both.sort_values('absdiff')
    fwd = both.groupby(['date', 'exdate']).head(n_strikes).groupby(['date', 'exdate'])['F'].median()
    return fwd.rename('F0')


# ---------------------------------------------------------------------------
# 4. Black-Scholes with dividend yield (vectorised) and implied volatility
# ---------------------------------------------------------------------------

def _d1(vol, S, K, tau, r, q):
    return (np.log(S / K) + (r - q + 0.5 * vol ** 2) * tau) / (vol * np.sqrt(tau))


def bs_price(vol, S, K, tau, r, q, is_put):
    d1 = _d1(vol, S, K, tau, r, q)
    d2 = d1 - vol * np.sqrt(tau)
    dfq, dfr = np.exp(-q * tau), np.exp(-r * tau)
    call = S * dfq * norm.cdf(d1) - K * dfr * norm.cdf(d2)
    put = K * dfr * norm.cdf(-d2) - S * dfq * norm.cdf(-d1)
    return np.where(is_put, put, call)


def implied_vol(price, S, K, tau, r, q, is_put, lo=1e-4, hi=5.0, n_iter=100):
    """Vectorised bisection. NaN where the price violates no-arbitrage bounds."""
    price, S, K, tau, r, q = (np.asarray(a, float) for a in (price, S, K, tau, r, q))
    is_put = np.asarray(is_put, bool)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    f_lo = bs_price(a, S, K, tau, r, q, is_put) - price
    f_hi = bs_price(b, S, K, tau, r, q, is_put) - price
    ok = (f_lo < 0) & (f_hi > 0) & (tau > 0)
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        fm = bs_price(m, S, K, tau, r, q, is_put) - price
        left = fm > 0
        b = np.where(left, m, b)
        a = np.where(left, a, m)
    iv = 0.5 * (a + b)
    iv[~ok] = np.nan
    return iv


def bs_greeks_normalised(vol, M, tau, r, q, is_put, norm_factor=100.):
    """
    Greeks with spot normalised to norm_factor (S_n = 100, K_n = 100 / M),
    in the same units as the original repo's *_n columns.
    """
    S = np.full(len(vol), norm_factor)
    K = norm_factor / np.asarray(M, float)
    d1 = _d1(vol, S, K, tau, r, q)
    d2 = d1 - vol * np.sqrt(tau)
    dfq = np.exp(-q * tau)
    pdf = norm.pdf(d1)
    delta = dfq * norm.cdf(d1) - np.where(is_put, dfq, 0.)
    gamma = dfq * pdf / (S * vol * np.sqrt(tau))
    vega = S * dfq * pdf * np.sqrt(tau)
    vanna = -dfq * pdf * d2 / vol
    return delta, gamma, vega, vanna


# ---------------------------------------------------------------------------
# 5. One-step-ahead information
# ---------------------------------------------------------------------------

def add_next(opt, spot, cal, k, key, next_price='traded', max_gap_days=7):
    """
    Join option price, volume and implied vol k trading days ahead, plus S.
    next_price:
        'traded' : V_k = close only if that contract traded on the next date
                   (untraded -> NaN -> sample dropped later). Mirrors the
                   paper's Euro Stoxx treatment (needs an actual trade).
        'settle' : if untraded, use NSE's settlement price instead
                   (robustness check for the information-leakage discussion).
    """
    nxt = next_date_map(cal, k)
    opt[f'date{key}'] = opt['date'].map(nxt)
    gap = (opt[f'date{key}'] - opt['date']).dt.days
    # never hedge across a hole in the data (missing files)
    opt.loc[gap > max_gap_days * k, f'date{key}'] = pd.NaT
    opt[f'cdays{key}'] = (opt[f'date{key}'] - opt['date']).dt.days
    opt[f'S{key}'] = opt[f'date{key}'].map(spot)

    fut = opt[['date', 'optionid', 'close', 'settle', 'volume', 'implvol0']].copy()
    if next_price == 'traded':
        fut['V'] = np.where(fut['volume'] > 0, fut['close'], np.nan)
    elif next_price == 'settle':
        fut['V'] = np.where(fut['volume'] > 0, fut['close'], fut['settle'])
    else:
        raise ValueError(next_price)
    fut = fut.rename(columns={'date': f'date{key}', 'V': f'V{key}',
                              'volume': f'volume{key}', 'implvol0': f'implvol{key}'})
    fut = fut[[f'date{key}', 'optionid', f'V{key}', f'volume{key}', f'implvol{key}']]
    opt = opt.merge(fut, on=[f'date{key}', 'optionid'], how='left')
    # an option that expired between t and t+k has no next price; drop via NaN
    return opt


# ---------------------------------------------------------------------------
# 6. Full cleaning pipeline -> CleanData/processed.csv
# ---------------------------------------------------------------------------

def _removal(n_before, n_after, n_ori, msg):
    print(f'{msg}: removed {n_before - n_after} ({(n_before - n_after) / max(n_ori, 1):.2%} '
          f'of original), {n_after} left')


def build_processed(
        raw_dir,
        offset_dict,
        index_file=None,
        rates_dir=None,
        symbol='NIFTY',
        date_begin=None,
        date_end=None,
        trading_days=248.,
        const_rate=0.065,
        norm_factor=100.,
        min_volume=1,
        min_price=0.05,
        dividend='parity',
        next_price='traded',
        extra_holidays=None):
    """
    Produce the dataframe that 1_Clean.ipynb writes to CleanData/processed.csv.
    offset_dict: {'1D': [1, '_1D'], '2D': [2, '_2D'], ...} with integer
                 numbers of *trading days* as the first entry.
    """
    raw = load_raw(raw_dir, symbol, date_begin, date_end)
    cal = trading_calendar(raw)
    hol = inferred_holidays(cal, extra_holidays)
    per_year = pd.Series(1, index=hol).groupby(hol.year).sum().to_dict() if len(hol) else {}
    print(f'Trading days: {len(cal)} from {cal.min().date()} to {cal.max().date()}. '
          f'Inferred non-trading weekdays per year: {per_year} '
          '(NSE has ~12-17; many more means missing files).')

    # --- spot -------------------------------------------------------------
    spot, spot_src = load_spot(raw, index_file)
    rates = load_rates(rates_dir, cal, const_rate)

    opt = raw[raw['instr'] == 'OPT'].copy()
    opt['optionid'] = (opt['exdate'].dt.strftime('%Y%m%d') + '_'
                       + opt['K'].map(lambda k: f'{k:g}') + '_' + opt['cp'])
    opt['tau0'] = time_to_maturity(opt['date'], opt['exdate'], hol, trading_days)
    opt['cdays_exp'] = (opt['exdate'] - opt['date']).dt.days
    opt['r'] = rate_to_expiry(opt['date'], opt['cdays_exp'], rates)
    opt['short_rate'] = rates.iloc[:, 0].reindex(opt['date']).values

    missing = spot.isna()
    if missing.any():
        # fallback: nearest-expiry parity forward discounted at r (q ~ 0 over days)
        tmp = opt.copy()
        tmp['S0'] = np.nan
        guess = tmp.groupby('date').apply(
            lambda g: g.loc[(g['cp'] == 'C') & (g['volume'] > 0), 'K'].median(),
            include_groups=False)
        tmp['S0'] = tmp['date'].map(guess)
        fwd = parity_forward(tmp, max_dist=0.03).reset_index()
        fwd = fwd.merge(opt[['date', 'exdate', 'tau0', 'r']].drop_duplicates(['date', 'exdate']),
                        on=['date', 'exdate'])
        fwd = fwd[fwd['tau0'] > 0].sort_values('tau0').groupby('date').head(1)
        s_fb = (fwd['F0'] * np.exp(-fwd['r'] * fwd['tau0'])).values
        s_fb = pd.Series(s_fb, index=fwd['date'].values)
        fill = missing & spot.index.isin(s_fb.index)
        spot[fill] = s_fb.reindex(spot.index)[fill]
        spot_src[fill] = 'parity_fallback'
        print(f'WARNING: {fill.sum()} days have no index close; spot approximated from '
              'put-call parity. Provide nifty_index.csv for exact values.')
    print(f'Spot source counts: {spot_src.value_counts().to_dict()}')
    opt['S0'] = opt['date'].map(spot)
    opt = opt[opt['S0'].notna()]

    # --- forward and dividend yield ----------------------------------------
    if dividend == 'parity':
        fwd = parity_forward(opt)
        opt = opt.join(fwd, on=['date', 'exdate'])
        q = opt['r'] - np.log(opt['F0'] / opt['S0']) / opt['tau0']
        q[(opt['tau0'] <= 0) | (q.abs() > 0.5)] = np.nan
        opt['q'] = q
        q_day = opt.loc[opt['tau0'] >= 5 / trading_days].groupby('date')['q'].median()
        opt['q'] = opt['q'].fillna(opt['date'].map(q_day)).fillna(0.)
        print(f'Implied dividend yield q: median {opt["q"].median():.4f}, '
              f'IQR [{opt["q"].quantile(.25):.4f}, {opt["q"].quantile(.75):.4f}]')
        # Spot sanity check: discounted near-expiry parity forward should be ~ spot.
        near = (opt.dropna(subset=['F0'])
                .loc[lambda x: (x['tau0'] > 0) & (x['tau0'] <= 10 / trading_days)]
                .drop_duplicates(['date', 'exdate'])
                .sort_values('tau0').groupby('date').head(1))
        dev = (near['F0'] * np.exp(-near['r'] * near['tau0']) / near['S0'] - 1).abs()
        dev.index = near['date'].values
        print(f'Spot check vs near-expiry parity forward on {len(dev)} days: '
              f'median |diff| {dev.median():.3%}, days > 1%: {(dev > 0.01).sum()}')
        if (dev > 0.01).any():
            print(dev[dev > 0.01].sort_values(ascending=False).head(10).to_string())
    else:
        opt['F0'] = np.nan
        opt['q'] = 0.

    # --- implied vol for every traded row (needed for t and t+k) -----------
    opt['is_put'] = opt['cp'] == 'P'
    opt['implvol0'] = np.nan
    tr = (opt['volume'] > 0) & (opt['tau0'] > 0) & (opt['close'] > 0)
    opt.loc[tr, 'implvol0'] = implied_vol(
        opt.loc[tr, 'close'], opt.loc[tr, 'S0'], opt.loc[tr, 'K'], opt.loc[tr, 'tau0'],
        opt.loc[tr, 'r'], opt.loc[tr, 'q'], opt.loc[tr, 'is_put'])

    # --- next-period information (uses all rows, before any filtering) -----
    for _, (k, key) in offset_dict.items():
        opt = add_next(opt, spot, cal, k, key, next_price=next_price)

    # --- cleaning (mirrors OptionMetrics/1_Clean.ipynb) --------------------
    df = opt
    ori = len(df)
    print(f'\nNIFTY option rows before cleaning: {ori}')
    n = len(df); df = df[df['volume'] >= min_volume]; _removal(n, len(df), ori, 'Zero / low volume today')
    n = len(df); df = df[df['close'] >= min_price]; _removal(n, len(df), ori, f'Close below {min_price}')
    n = len(df); df = df[df['tau0'] > 0]; _removal(n, len(df), ori, 'Expiry day')
    disc_S = df['S0'] * np.exp(-df['q'] * df['tau0'])
    disc_K = df['K'] * np.exp(-df['r'] * df['tau0'])
    neg_tv = ((~df['is_put']) & (disc_S - disc_K >= df['close'])) | \
             (df['is_put'] & (disc_K - disc_S >= df['close']))
    n = len(df); df = df[~neg_tv]; _removal(n, len(df), ori, 'Negative time value')
    df = df.assign(M0=df['S0'] / df['K'])
    deep = ((~df['is_put']) & (df['M0'] > 2.0)) | (df['is_put'] & (df['M0'] < 0.5))
    n = len(df); df = df[~deep]; _removal(n, len(df), ori, 'Deep in-the-money')
    n = len(df); df = df[df['implvol0'].notna()]; _removal(n, len(df), ori, 'Implied vol not solvable')

    # --- greeks and repo column names ---------------------------------------
    df = df.copy()
    d, g, v, va = bs_greeks_normalised(
        df['implvol0'].values, df['M0'].values, df['tau0'].values,
        df['r'].values, df['q'].values, df['is_put'].values, norm_factor)
    df['delta_bs'], df['gamma_n'], df['vega_n'], df['vanna_n'] = d, g, v, va
    df['cp_flag'] = np.where(df['is_put'], 'OP', 'OC')
    df['cp_int'] = df['is_put'].astype(int)
    df['V0'] = df['close']

    # normalise prices so that S0 = norm_factor
    to_norm = ['S0', 'V0', 'K'] + [f'S{v[1]}' for v in offset_dict.values()] \
              + [f'V{v[1]}' for v in offset_dict.values()]
    scale = (df['S0'] / norm_factor).values
    for c in to_norm:
        df[f'{c}_n'] = df[c].values / scale

    keep = (['date', 'exdate', 'optionid', 'K', 'cp_flag', 'cp_int', 'V0', 'S0', 'volume', 'oi',
             'tau0', 'cdays_exp', 'r', 'short_rate', 'q', 'F0', 'M0',
             'implvol0', 'delta_bs', 'gamma_n', 'vega_n', 'vanna_n']
            + [c for v in offset_dict.values() for c in
               (f'date{v[1]}', f'cdays{v[1]}', f'S{v[1]}', f'V{v[1]}',
                f'volume{v[1]}', f'implvol{v[1]}')]
            + [f'{c}_n' for c in to_norm])
    df = df[keep].sort_values(['date', 'exdate', 'K', 'cp_flag']).reset_index(drop=True)
    print(f'\nSamples stored: {len(df)} '
          f'(calls {int((df["cp_int"] == 0).sum())}, puts {int((df["cp_int"] == 1).sum())})')
    return df, spot.rename('S0'), spot_src
