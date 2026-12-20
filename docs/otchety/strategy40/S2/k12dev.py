"""Time-limited S2 inputs, causal M10 panel and append-only attempt records."""
import hashlib
import json
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from gap58 import NAMES, EXPECTED_ROWS, WARMUP, START, END, UPPER, EXPECTED_DAYS

HERE = Path(__file__).resolve().parent
TEMP = HERE.parents[3] / 'data/run/strategy40/S2'
BARS = (HERE.parents[4] / 'PhD_Vol_trading_gl3v_kontr/moex_volatility/kontr/out'
        / 'pravila/razrabotka/bars_10m.parquet')
RATE = TEMP.parent / 'references/s2_rates.csv'
INPUTS = {BARS: '9cba675ea83bcf09ad66d88ab351cf2f626616f817516092cb5b8a099e4bf2bb',
          RATE: 'b1690811f656ffeac58b17ffc88d3dbad6fd216bb87294ce0e07ae57bfe03487'}
GRID = np.arange(590, 1121, 10)
M = len(NAMES)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False,
                               allow_nan=False, default=lambda x: x.tolist()) + '\n')


@contextmanager
def attempt(name, files, folder=HERE):
    if not __debug__:
        raise RuntimeError('checks required')
    log = folder / 'journal.jsonl'
    TEMP.mkdir(parents=True, exist_ok=True)
    loc = TEMP / name
    loc.mkdir()

    def save(state, **detail):
        with log.open('a') as f:
            stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
            print(json.dumps(dict(id=name, utc=stamp, state=state, **detail),
                             ensure_ascii=False, sort_keys=True), file=f)

    stem='' if folder==HERE else '../'
    sources=[stem+x for x in ('k12dev.py','gap58.py','model58.py')]+['PLAN.csv','PROTOCOL.md',*files]
    save('START', command=sys.argv[1:], code={p: sha(folder / p) for p in sources},
         inputs={p.name: h for p, h in INPUTS.items()})
    try:
        for path, digest in INPUTS.items():
            assert path.resolve(strict=True) == path and sha(path) == digest
        yield loc
        save('COMPLETE', output={p.name: sha(p) for p in sorted(loc.iterdir())})
    except BaseException as e:
        save('ERROR', error=repr(e)[:300])
        raise


def past(x, count, limit, mad=False):
    """Last count finite values, age <= limit. Missing calendar cells survive."""
    out = np.full(x.shape, np.nan)
    for j in range(x.shape[1]):
        valid = np.flatnonzero(np.isfinite(x[:, j]))
        if len(valid) < count:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(x[valid, j], count)
        val = np.median(windows, axis=1)
        if mad:
            val = 1.4826 * np.median(abs(windows - val[:, None]), axis=1)
        idx = np.arange(len(x))
        left = np.searchsorted(valid, idx) - count
        use = (left >= 0) & (valid[left.clip(min=0)] >= idx - limit)
        out[use, j] = val[left[use]]
    return out


def lot_series(volume):
    daily = np.gcd.reduce(np.nan_to_num(volume).astype(np.int64), axis=2)
    result = np.zeros_like(daily)
    windows = np.lib.stride_tricks.sliding_window_view(daily[:-1], 20, axis=0)
    result[20:] = np.where(windows.min(axis=2) > 0, np.gcd.reduce(windows, axis=2), 0)
    return daily, result


def rf_calendar(days):
    r = pd.read_csv(RATE)
    r.index = pd.to_datetime(r.data_vstupleniya)
    assert r.index.is_unique and r.index.max() <= pd.Timestamp(END)
    yearly = r.stavka_pct.sort_index().reindex(days, method='ffill').to_numpy() / 100
    assert np.isfinite(yearly).all() and (yearly > 0).all()
    return yearly / 365 * np.r_[1, np.diff(days.to_numpy().astype('datetime64[D]')).astype(int)]


def panel():
    f = pq.read_table(BARS, filters=[('datetime', '>=', pd.Timestamp(WARMUP).to_pydatetime()),
                                     ('datetime', '<', pd.Timestamp(UPPER).to_pydatetime())],
                      columns=['ticker', 'datetime', 'sessiya', 'open', 'high', 'low', 'close',
                               'volume']).to_pandas()
    t = f.datetime
    assert len(f) == EXPECTED_ROWS and t.notna().all() and t.dt.tz is None
    assert set(f.ticker) == set(NAMES) and not f.duplicated(['datetime', 'ticker']).any()
    assert t.min().date().isoformat() == WARMUP and t.max().date().isoformat() == END
    assert t.eq(t.dt.floor('10min')).all()
    dates = t.dt.normalize()
    coverage = f.groupby(dates).ticker.nunique()
    calendar = coverage[coverage >= 9].index
    start = calendar.get_loc(START)
    days = calendar[start:]
    assert len(days) == EXPECTED_DAYS and days[-1] == pd.Timestamp(END)
    minutes = t.dt.hour * 60 + t.dt.minute
    main = f.sessiya.eq('osnovnaya')
    off = main & ~minutes.isin(GRID)
    assert (minutes[off] == 1130).all() and off.sum() == 17
    extra = dates[off].dt.date.astype(str).value_counts().to_dict()
    main &= ~off
    use = main & dates.isin(calendar) & (~f.ticker.eq('IRAO') | (dates > '2015-01-20'))
    i = calendar.get_indexer(dates[use])
    j = pd.Index(NAMES).get_indexer(f.ticker[use])
    k = (minutes[use].to_numpy() - GRID[0]) // 10
    arrays = {}
    for c in ('open', 'high', 'low', 'close', 'volume'):
        x = f.loc[use, c].to_numpy(float)
        assert np.isfinite(x).all() and (x > 0).all()
        if c == 'volume':
            assert np.equal(x, np.floor(x)).all()
        else:
            x = np.where(j == NAMES.index('VTBR'), x / 5000., x)
        a = np.full((len(calendar), M, len(GRID)), np.nan)
        a[i, j, k] = x
        arrays[c] = a
    p = SimpleNamespace(calendar=calendar, days=days, first=start, split=int((days.year < 2019).sum()),
                        extra=extra, rf=rf_calendar(days), **arrays)
    for v in (p.open, p.close):
        assert not ((v < p.low) | (v > p.high)).any()
    eligible = dates.isin(calendar) & (~f.ticker.eq('IRAO') | (dates > '2015-01-20'))
    last = f.loc[eligible, ['ticker','datetime','close']].sort_values('datetime')
    by_date = last.groupby([last.datetime.dt.normalize(), 'ticker']).close.last()
    p.eod = by_date.unstack().reindex(index=calendar,columns=NAMES).to_numpy(float)
    p.eod[:, NAMES.index('VTBR')] /= 5000
    assert (p.eod[np.isfinite(p.eod)] > 0).all()
    p.present = np.isfinite(p.close)
    p.daily, p.lot = lot_series(p.volume)
    p.med = {}
    p.nbars = p.present.sum(2)
    assert p.nbars[start:].min() > 0
    return p


def cap(p, k, upper=False):
    if (k, upper) not in p.med:
        amounts = (p.high if upper else p.low)[:, :, k] * p.volume[:, :, k]
        p.med[k, upper] = past(np.where(p.present[:, :, -1], amounts, np.nan), 20, 40)
    return p.med[k, upper]


def inspect(p):
    rows = {}
    for j, name in enumerate(NAMES):
        a = p.lot[p.first:, j]
        b = p.daily[p.first:, j]
        rows[name] = dict(lots=dict(zip(*[u.tolist() for u in np.unique(a, return_counts=True)])),
                          changed=int((a[1:] != a[:-1]).sum()), daily_conflict=int((a % b != 0).sum()),
                          missing=dict(zip(('auction', 'first', 'entry', 'delayed', 'deadline', 'close'),
                                           (~p.present[p.first:, j, [0, 1, 2, 3, 28, 53]]).sum(0).tolist())),
                          cap_missing=int(np.isnan(cap(p, 2)[p.first:, j]).sum()))
    return dict(rows=rows, extra=p.extra, dates=len(p.days), warmup=p.first, split=p.split,
                versions=[np.__version__, pd.__version__, sys.version.split()[0]])


if __name__ == '__main__':
    with attempt(sys.argv[1], ['CARD58v2.md']) as out:
        report = inspect(panel())
        write(out / 'source.json', report)
        print(report)
