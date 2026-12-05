"""
Download NSE F&O bhavcopies (and NIFTY 50 daily closes) for a date range.

Run this on YOUR OWN computer (NSE blocks cloud servers):

    pip install requests pandas
    python 0_Download.py --start 2023-01-01 --end 2026-10-31 --out ../data/NIFTY/RawData

What it does
------------
* For each weekday in the range it downloads the F&O bhavcopy zip:
    - up to 05-Jul-2024 : old format   fo02JAN2023bhav.csv.zip
    - from 08-Jul-2024  : UDiFF format BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip
  (if the expected format is missing it also tries the other one).
* Holidays simply have no file (HTTP 404) and are logged as "no_file".
* Files already on disk are skipped, so you can stop and re-run any time.
* With --nifty-only (default) each day is shrunk to NIFTY rows only and saved
  as a small .csv (same columns as the original, so the cleaning code reads it).
  Use --keep-full to keep NSE's original zips instead.
* --index also downloads NSE's daily index-close file and builds
  nifty_index.csv (needed for the old-format period, which has no spot price).

Output
------
    RawData/fo_bhavcopy/YYYY/<file>.csv  (or .zip with --keep-full)
    RawData/nifty_index.csv              (with --index)
    RawData/download_log.csv             one row per weekday with status
"""
import argparse
import io
import os
import random
import sys
import time
import zipfile

import pandas as pd

try:
    import requests
except ImportError:
    sys.exit('Please run: pip install requests pandas')


ARCHIVE = 'https://nsearchives.nseindia.com'
HOME = 'https://www.nseindia.com'
UDIFF_START = pd.Timestamp('2024-07-08')

HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                   '(KHTML, like Gecko) Chrome/131.0 Safari/537.36'),
    'Accept': '*/*',
    'Accept-Language': 'en-US,en;q=0.9',
    'Referer': 'https://www.nseindia.com/all-reports-derivatives',
}


def url_old(d):
    mon = d.strftime('%b').upper()
    return (f'{ARCHIVE}/content/historical/DERIVATIVES/{d:%Y}/{mon}/'
            f'fo{d:%d}{mon}{d:%Y}bhav.csv.zip')


def url_udiff(d):
    return f'{ARCHIVE}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip'


def url_index(d):
    return f'{ARCHIVE}/content/indices/ind_close_all_{d:%d%m%Y}.csv'


class NSESession:
    def __init__(self, pause=(0.6, 1.4)):
        self.pause = pause
        self.s = None
        self.refresh()

    def refresh(self):
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        try:  # visiting the home page sets the cookies NSE expects
            self.s.get(HOME, timeout=20)
            self.s.get(HOME + '/all-reports-derivatives', timeout=20)
        except requests.RequestException as e:
            print(f'  warm-up failed ({e}); continuing')

    def get(self, url, tries=4):
        for attempt in range(tries):
            time.sleep(random.uniform(*self.pause))
            try:
                r = self.s.get(url, timeout=30)
            except requests.RequestException as e:
                print(f'  network error ({e}), retry {attempt + 1}')
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 200:
                return r.content, 200
            if r.status_code == 404:
                return None, 404
            # 401/403/429/5xx: new cookies, back off, retry
            print(f'  HTTP {r.status_code}, refreshing session (retry {attempt + 1})')
            time.sleep(5 * (attempt + 1))
            self.refresh()
        return None, -1


def is_zip(content):
    return content is not None and content[:2] == b'PK'


def nifty_only(zip_bytes):
    """Return (csv_name, csv_bytes) with NIFTY rows only, original columns kept."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        name = next(n for n in zf.namelist()
                    if n.lower().endswith('.csv') and not n.endswith('/'))
        df = pd.read_csv(io.BytesIO(zf.read(name)), low_memory=False)
    df.columns = df.columns.str.strip()
    if 'TckrSymb' in df.columns:
        df = df[df['TckrSymb'].astype(str).str.strip() == 'NIFTY']
    else:
        df = df[df['SYMBOL'].astype(str).str.strip() == 'NIFTY']
    return name, df.to_csv(index=False).encode()


def already_have(folder, d):
    if not os.path.isdir(folder):
        return False
    tags = (f'{d:%Y%m%d}_F_0000', f'fo{d:%d}{d.strftime("%b").upper()}{d:%Y}bhav')
    return any(any(t in f for t in tags) for f in os.listdir(folder))


def download_bhavcopies(sess, days, out_dir, keep_full):
    log = []
    for i, d in enumerate(days, 1):
        folder = os.path.join(out_dir, 'fo_bhavcopy', f'{d:%Y}')
        if already_have(folder, d):
            log.append((d.date(), 'exists', ''))
            continue
        order = [url_udiff, url_old] if d >= UDIFF_START else [url_old, url_udiff]
        status, used = 'no_file', ''
        for make_url in order:
            content, code = sess.get(make_url(d))
            if code == 200 and is_zip(content):
                os.makedirs(folder, exist_ok=True)
                if keep_full:
                    fname = os.path.basename(make_url(d))
                    open(os.path.join(folder, fname), 'wb').write(content)
                else:
                    try:
                        name, csv_bytes = nifty_only(content)
                    except Exception as e:  # unexpected file layout: keep the original zip
                        print(f'  could not filter ({e}); saving original zip')
                        fname = os.path.basename(make_url(d))
                        open(os.path.join(folder, fname), 'wb').write(content)
                    else:
                        # zip members can sit in sub-folders, e.g.
                        # 'fo13FEB2023bhav_revised.csv/fo13FEB2023bhav.csv'
                        name = os.path.basename(name.replace('\\', '/'))
                        open(os.path.join(folder, name), 'wb').write(csv_bytes)
                status, used = 'ok', make_url(d)
                break
            if code == 200:  # 200 but not a zip -> NSE served an HTML page
                status = 'blocked_html'
            elif code == -1:
                status = 'failed'
        log.append((d.date(), status, used))
        print(f'[{i}/{len(days)}] {d.date()} {status}')
    return pd.DataFrame(log, columns=['date', 'status', 'url'])


def download_index(sess, days, out_dir):
    rows = []
    for i, d in enumerate(days, 1):
        content, code = sess.get(url_index(d))
        if code != 200 or content is None or content[:1] == b'<':
            continue
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception:
            continue
        df.columns = [c.strip() for c in df.columns]
        name_col = next(c for c in df.columns if 'name' in c.lower())
        close_col = next(c for c in df.columns if 'clos' in c.lower())
        hit = df[df[name_col].astype(str).str.strip().str.lower() == 'nifty 50']
        if len(hit):
            rows.append((d.date(), float(str(hit[close_col].iloc[0]).replace(',', ''))))
        if i % 50 == 0:
            print(f'  index closes: {i}/{len(days)}')
    out = pd.DataFrame(rows, columns=['date', 'close'])
    path = os.path.join(out_dir, 'nifty_index.csv')
    out.to_csv(path, index=False)
    print(f'Saved {len(out)} NIFTY 50 closes to {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='2023-01-01')
    ap.add_argument('--end', default='2026-10-31')
    ap.add_argument('--out', default='../data/NIFTY/RawData')
    ap.add_argument('--keep-full', action='store_true', help='keep original zips (all symbols)')
    ap.add_argument('--index', action='store_true', help='also build nifty_index.csv')
    ap.add_argument('--index-only', action='store_true')
    args = ap.parse_args()

    days = pd.bdate_range(args.start, args.end)
    os.makedirs(args.out, exist_ok=True)
    sess = NSESession()

    if not args.index_only:
        log = download_bhavcopies(sess, days, args.out, args.keep_full)
        log_path = os.path.join(args.out, 'download_log.csv')
        log.to_csv(log_path, index=False)
        print('\nSummary:', log['status'].value_counts().to_dict())
        print('"no_file" rows should be NSE holidays only (about 12-17 per year).')
        print(f'Log written to {log_path}')
        if (log['status'].isin(['failed', 'blocked_html'])).any():
            print('Some days failed: just run the same command again; done days are skipped.')
    if args.index or args.index_only:
        download_index(sess, days, args.out)


if __name__ == '__main__':
    main()
