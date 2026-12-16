"""K834 quality release: guarded by independently checked support and forecasts."""
import json
import sys
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT, source, evaluate, metrics
from . import pair591 as p
from .queue831 import RULES

DIR = ROOT / 'early_831'
OUT = ROOT / 'deep_831'
REFS = ['XP', 'T0', 'C_J', 'L_J', 'D', 'R', 'C', 'S', 'M']


def decisions(ledger, groups, support):
    rows = []
    for (tag, h), sub in ledger.groupby(['branch', 'h']):
        flags = support[(support.branch == tag) & (support.h == h)].set_index('block').active.astype(bool)
        q = sub.pivot(index='block', columns='rule', values='loss')
        win = flags & (q.F + 1.e-12 < q[REFS].min(1))
        for field in ('mae', 'rmse'):
            a = sub.pivot(index='block', columns='rule', values=field)
            win &= (a.F <= a.XP) & (a.F <= a.L_J)
        names = groups[(groups.branch == tag) & (groups.h == h) & (groups.axis == 'ticker')]
        a = names.pivot(index='key', columns='rule', values='dq')
        n = int((a.F + 1.e-12 < a[REFS].min(1)).sum())
        quarterly = win.index.str.contains('Q')
        wins, outer = int(win[quarterly].sum()), int(win[~quarterly].item())
        rows.append(dict(branch=tag, h=h, rule='F', quarters=wins, total_quarters=int(quarterly.sum()),
                         outer=outer, names=n, passed=int(wins * 4 >= int(quarterly.sum()) * 3 and outer and n >= 9)))
    return pd.DataFrame(rows)


def run(check):
    validation = json.loads((ROOT / 'review_831/validation.json').read_text())
    assert validation['passed'] and validation['files'] == 54, 'independent forecast audit required'
    anchors = json.loads((ROOT / 'revision_831/anchor_audit.json').read_text())
    assert anchors['passed'] and anchors['files'] == 54, 'h-specific source/anchor audit required'
    gates = pd.read_csv(DIR / 'gate.csv')
    assert len(gates) == 6 and gates.passed.eq(1).all(), 'support required before current y'
    support = pd.read_csv(DIR / 'support.csv', dtype={'block': str})
    tables, days = dict(ledger=[], groups=[]), []
    panels = {tag: source(f'{year}-12-31') for tag, year in [('full', 2016), ('T2019', 2018)]}
    for path in sorted(DIR.glob('*.npz')):
        tag, block, h = path.stem.split('_')
        h = int(h)
        key = dict(branch=tag, block=block, h=h)
        with np.load(path) as a, np.load(ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old:
            np.testing.assert_array_equal(a['query_s'], old['s'])
            np.testing.assert_array_equal(a['names'], old['names'])
            np.testing.assert_array_equal(a['query_LJ'], old['L_J'])
            np.testing.assert_array_equal(a['query_B'], old['B'])
            forecasts = {name: old[name] for name in ['B', 'XP', 'T0', 'C_J', 'L_J', 'D', 'R']}
            forecasts.update(dict(zip(RULES, a['forecasts'])))
            annual = 'Q' not in block
            hashes = {name: sha256(np.ascontiguousarray(value, dtype='<f8').tobytes()).hexdigest()
                      for name, value in forecasts.items()}
            t = p.query(panels[tag], old['s'], list(old['names']))['t']
            local = dict(ledger=[], groups=[])
            evaluate(old['names'], old['s'], annual, old['y'], forecasts, t, hashes, local)
            for name in local:
                tables[name].extend(dict(**key, **row) for row in local[name])
            if annual:
                y = old['y']
                scale = 17 * (y > 0).sum(0)
                candidate = metrics(y, forecasts['F'])[0]
                for name in REFS:
                    gain = ((metrics(y, forecasts[name])[0] - candidate) / scale).sum(1)
                    days.extend(dict(**key, control=name, date=str(d), gain=float(v))
                                for d, v in zip(old['s'], gain))
        print(tag, block, h, flush=True)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    frames['days'] = pd.DataFrame(days)
    frames['decision'] = decisions(frames['ledger'], frames['groups'], support)
    assert len(frames['ledger']) == 594
    OUT.mkdir(exist_ok=True)
    for name, frame in frames.items():
        contents = frame.to_csv(index=False).encode()
        path = OUT / (name + '.csv')
        if check:
            assert path.read_bytes() == contents, path
        else:
            with path.open('xb') as stream:
                stream.write(contents)
    print('ADMISSION', int(frames['decision'].passed.sum()), '/6')


if __name__ == '__main__':
    if '--release' not in sys.argv:
        raise SystemExit('use --release [--check]; support/review guards are mandatory')
    run('--check' in sys.argv)
