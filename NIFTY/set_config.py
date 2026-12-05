"""
Change settings in setup.py from the terminal, without opening an editor.

    python set_config.py                      # show the current settings
    python set_config.py FREQ=2D              # change one setting
    python set_config.py FREQ=1D MIN_TAU_Days=10 FEATURE_SET=delta_vega_vanna

Text settings (FREQ, FEATURE_SET, WINDOW_SCHEME, NEXT_PRICE, OUTACT, DIVIDEND)
are quoted automatically. Numbers, True/False and None are written as they are.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SETUP = os.path.join(HERE, 'setup.py')

SHOW = ['FREQ', 'MIN_TAU_Days', 'WINDOW_SCHEME', 'NEXT_PRICE', 'FEATURE_SET',
        'OUTACT', 'EPOCHS', 'BATCH_SIZE', 'EARLY_STOP_PATIENCE',
        'REMOVE_TMR_ZERO_VOLUME', 'DATE_BEGIN', 'DATE_END']

ALLOWED = {
    'FREQ': ['1D', '2D', '5D'],
    'WINDOW_SCHEME': ['paper', 'short', 'single'],
    'NEXT_PRICE': ['traded', 'settle'],
    'FEATURE_SET': ['normal_feature', 'delta_vega', 'delta_vega_vanna'],
    'OUTACT': ['linear', 'normcdf'],
    'DIVIDEND': ['parity', 'zero'],
}


def current(text, key):
    m = re.search(rf'^{key} = (.+?)(\s+#.*)?$', text, flags=re.M)
    return m.group(1).strip() if m else None


def main():
    text = open(SETUP, encoding='utf-8').read()
    for arg in sys.argv[1:]:
        if '=' not in arg:
            sys.exit(f'Use KEY=VALUE, got: {arg}')
        key, val = arg.split('=', 1)
        key, val = key.strip(), val.strip().strip('"\'')
        old = current(text, key)
        if old is None:
            sys.exit(f'{key} not found in setup.py')
        if key in ALLOWED and val not in ALLOWED[key]:
            sys.exit(f'{key} must be one of {ALLOWED[key]}')
        new = f"'{val}'" if old.startswith(("'", '"')) else val
        text = re.sub(rf'^({key} = ).+?(\s+#.*)?$',
                      lambda m: m.group(1) + new + (m.group(2) or ''),
                      text, count=1, flags=re.M)
        print(f'{key}: {old} -> {new}')
    if len(sys.argv) > 1:
        open(SETUP, 'w', encoding='utf-8').write(text)
    print('\nCurrent settings in setup.py:')
    for k in SHOW:
        print(f'  {k:24s} {current(text, k)}')


if __name__ == '__main__':
    main()
