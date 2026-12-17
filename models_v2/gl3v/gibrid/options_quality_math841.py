"""Exact legacy masked M17 scoring and frozen K844 decisions; no data IO."""
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import evaluate, metrics

OLD = ('XP', 'T0', 'C_J', 'L_J', 'D', 'R', 'F835', 'V837', 'N838', 'A838',
       'K838', 'V838', 'I839', 'K839', 'S839')
RULES = ('B',)+OLD+('C840', 'H840', 'S840', 'K840', 'A841', 'L841', 'S841', 'K841')
REFS = OLD+('C840', 'H840', 'S840', 'K840', 'A841', 'L841', 'K841')


def score(names, s, annual, y, forecasts, t):
    if tuple(forecasts) != RULES or len(names) != 17 or y.shape != (len(s), 17):
        raise ValueError('OPTIONS841_QUALITY_RULE_GRID')
    for value in forecasts.values():
        if value.shape != y.shape or not np.isfinite(value).all() or not (value > 0).all():
            raise ValueError('OPTIONS841_QUALITY_FORECAST_DOMAIN')
    if not np.isfinite(y[y > 0]).all():
        raise ValueError('OPTIONS841_QUALITY_TARGET_DOMAIN')
    hashes = {k: sha256(np.ascontiguousarray(v, dtype='<f8').tobytes()).hexdigest()
              for k, v in forecasts.items()}
    rows = dict(ledger=[], groups=[])
    evaluate(names, s, annual, y, forecasts, t, hashes, rows)
    if len(rows['ledger']) != 24:
        raise ValueError('OPTIONS841_QUALITY_LEDGER24')
    days = []
    if annual:
        scale = 17*(y > 0).sum(axis=0)
        candidate = metrics(y, forecasts['S841'])[0]
        for rule in REFS:
            gain = ((metrics(y, forecasts[rule])[0]-candidate)/scale).sum(axis=1)
            days.extend(dict(control=rule, date=str(d), gain=float(g)) for d, g in zip(s, gain))
    return rows, days, hashes


def decisions(ledger, groups, support):
    output = []
    for (tag, h), rows in ledger.groupby(['branch', 'h']):
        flags = support[(support.branch == tag) & (support.h == h)].set_index('block').active.astype(bool)
        q = rows.pivot(index='block', columns='rule', values='loss')
        win = flags & (q.S841+1e-12 < q[list(REFS)].min(axis=1))
        for metric in ('rmse', 'mae'):
            a = rows.pivot(index='block', columns='rule', values=metric)
            win &= (a.S841 <= a.XP) & (a.S841 <= a.L_J)
        by_name = groups[(groups.branch == tag) & (groups.h == h) & (groups.axis == 'ticker')]
        a = by_name.pivot(index='key', columns='rule', values='dq')
        breadth = int((a.S841+1e-12 < a[list(REFS)].min(axis=1)).sum())
        quarterly = win.index.str.contains('Q')
        wins, outer = int(win[quarterly].sum()), int(win[~quarterly].item())
        output.append(dict(branch=tag, h=h, rule='S841', quarters=wins,
            total_quarters=int(quarterly.sum()), outer=outer, names=breadth,
            passed=int(4*wins >= 3*quarterly.sum() and outer and breadth >= 9)))
    return pd.DataFrame(output)
