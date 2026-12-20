"""Linear S5-02 books. Each role creates and validates its own binary input, then scales per bar."""
from __future__ import annotations

import numpy as np
import pandas as pd

from capital05_money import WEIGHT
from key01.link import own
from rank01.order import PRIMARY, exact, single, nbest
from r05_adapter import PAPERS, START, TRADE, LIMIT, require


def check_path(market, binary, requests):
    require(tuple(market['bumagi']) == PAPERS and set(market['bary']) == set(binary) ==
            set(PAPERS), 'fixed17')
    require({'ticker', 'entry', 'exit'} <= set(requests) and
            requests.ticker.isin(PAPERS).all() and
            not (requests.entry.isna() & requests.exit.notna()).any(), 'request key')
    actual = requests[requests.entry.notna()]
    require(not actual.duplicated(['ticker', 'entry']).any(), 'duplicate entry')
    starts, ends = set(), set()
    for ticker in PAPERS:
        bars = market['bary'][ticker]
        t = pd.DatetimeIndex(bars.vremya)
        v = binary[ticker]
        require(isinstance(v, np.ndarray) and v.shape == (len(t),) and
                v.dtype.kind in 'fiub' and np.isin(v, (0, 1)).all(), 'binary vector')
        require(len(t) and t.tz is None and not t.hasnans and t.is_unique and
                t.is_monotonic_increasing and t[0] >= START and t[-1] < LIMIT and
                t.normalize().equals(pd.DatetimeIndex(bars.den)), 'price axis')
        require(not np.any(v[t < TRADE]), 'warmup position')
        require(np.isfinite(bars[['open', 'close', 'div']]).all().all() and
                (bars[['open', 'close']] > 0).all().all(), 'price domain')
        edge = np.diff(v.astype(np.int8), prepend=0)
        bought = t[edge == 1]
        sold = t[edge == -1]
        require(len(bought) == len(sold) + int(v[-1]), 'position transitions')
        starts.update((ticker, stamp) for stamp in bought)
        ends.update((ticker, stamp, sold[j] if j < len(sold) else None)
                    for j, stamp in enumerate(bought))
    wanted = {(p, start, None if pd.isna(stop) else stop)
              for p, start, stop in actual[['ticker', 'entry', 'exit']].itertuples(index=False)}
    require(starts == set(zip(actual.ticker, actual.entry)) and ends == wanted,
            'position without matching fill')


def _peer(market, binary, size):
    """The C107 assembler only accepts binary positions. Use its independent linear reducer."""
    from c107_independent_book import _one, best5_tables
    require(size in (WEIGHT, 1.), 'unknown size')
    frames = [[] for _ in range(3)]
    trades = []
    for symbol in PAPERS:
        weights = binary[symbol].astype(np.float64) * size
        pos, daily, ledger, campaigns = _one(symbol, market['bary'][symbol], weights)
        for group, part in zip(frames, (pos, daily, ledger)):
            group.append(part)
        trades.extend(campaigns)
    table = pd.DataFrame.from_records(trades, columns=PRIMARY[:-1])
    table['trade_id'] = np.arange(len(table), dtype=np.int64)
    positions, dni, transitions = [pd.concat(group, ignore_index=True) for group in frames]
    rate = market['stavka']
    result = dict(positions=positions, dni=dni, transitions=transitions, trades=table,
                  rate=pd.DataFrame({'date': rate.index, 'rate': rate.to_numpy()}))
    result.update(best5_tables(dni, table))
    return result


def compare_campaigns(left, right):
    """Called after both publications. Never align ranks by sorting the saved frames."""
    for side in (left, right):
        own(side)
    a, b = single(left), single(right)
    for x, y in zip(a, b):
        if len(x):
            require(x.rezultat.dtype == y.rezultat.dtype == np.dtype(np.float64),
                    'result precision')
            require(np.array_equal(x.rezultat.to_numpy().view('uint64'),
                                   y.rezultat.to_numpy().view('uint64')), 'campaign sum')
        exact(x, y, list(x))
    n = len(a[0])
    cuts = {}
    for pct in (1, 5, 10):
        count = nbest(n, pct)
        la = a[1].trade_id.iloc[:count].tolist()
        lb = b[1].trade_id.iloc[:count].tolist()
        require(la == lb, 'different cutoff')
        cuts[pct] = len(la)
    return dict(n=n, cuts=cuts)


def calculate(market, role, binary, requests):
    """Validate all 17 and their own fills first. The peer never consumes the author's tables."""
    require(role in ('author', 'independent'), 'role')
    check_path(market, binary, requests)
    if role == 'author':
        from capital05_money import author
        tables, metrics = author(market, binary)
    else:
        from c107_independent_metrics import metrics as score
        tables = _peer(market, binary, WEIGHT)
        metrics = score(market, tables, 'S5')
    own(tables)
    t, _, _ = single(tables)
    a = requests[requests.entry.notna()]
    require(len(a) == len(t) and t.ves.eq(WEIGHT).all() and
            set(zip(a.ticker, a.entry)) == set(zip(t.ticker, t.vhod)), 'unmatched trade')
    tables['requests'] = requests
    return tables, metrics
