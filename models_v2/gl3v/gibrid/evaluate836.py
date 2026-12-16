"""K839 guarded quality of the fixed expanding sparse-VVIX procedure."""
import json
import sys
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT, source, evaluate, metrics
from . import pair591 as p, queue836 as rules

DIR = ROOT / 'early_836'
OUT = ROOT / 'deep_836'
REFS = ('XP', 'T0', 'C_J', 'L_J', 'D', 'R', 'F835', 'N', 'A', 'M', 'Q', 'K')


def decisions(ledger, groups, support):
    rows = []
    for (tag, h), sub in ledger.groupby(['branch', 'h']):
        flags = support[(support.branch == tag) & (support.h == h)].set_index('block').active.astype(bool)
        q = sub.pivot(index='block', columns='rule', values='loss')
        win = flags & (q.V + 1.e-12 < q[list(REFS)].min(1))
        for field in ('mae', 'rmse'):
            a = sub.pivot(index='block', columns='rule', values=field)
            win &= (a.V <= a.XP) & (a.V <= a.L_J)
        name_rows = groups[(groups.branch == tag) & (groups.h == h) & (groups.axis == 'ticker')]
        a = name_rows.pivot(index='key', columns='rule', values='dq')
        n = int((a.V + 1.e-12 < a[list(REFS)].min(1)).sum())
        quarterly = win.index.str.contains('Q')
        wins, outer = int(win[quarterly].sum()), int(win[~quarterly].item())
        rows.append(dict(branch=tag, h=h, rule='V', quarters=wins, total_quarters=int(quarterly.sum()),
                         outer=outer, names=n,
                         passed=int(wins * 4 >= int(quarterly.sum()) * 3 and outer and n >= 9)))
    return pd.DataFrame(rows)


def run(check):
    review = json.loads((ROOT / 'review_836/validation.json').read_text())
    assert review['passed'] and review['files'] == 54, 'independent end-to-end replay required'
    provenance = json.loads((OUT / 'anchor_provenance.json').read_text())
    assert provenance['passed'] and provenance['files'] == 54, 'own-cut source/horizon audit required'
    gate = pd.read_csv(DIR / 'gate.csv')
    assert len(gate) == 6 and gate.passed.eq(1).all(), 'support required before current y'
    support = pd.read_csv(DIR / 'support.csv', dtype={'block': str})
    tables, days = dict(ledger=[], groups=[]), []
    frames = {tag: source(f'{year}-12-31') for tag, year in [('full', 2016), ('T2019', 2018)]}
    paths = [path for path in sorted(DIR.glob('*.npz'))
             if not path.stem.startswith(('bank_', 'query_', 'nuisance_'))]
    assert len(paths) == 54
    for path in paths:
        tag, block, h = path.stem.split('_')
        h = int(h)
        key = dict(branch=tag, block=block, h=h)
        with np.load(path) as a, np.load(ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old, np.load(
                ROOT / 'early_835' / f'{tag}_{block}_{h}.npz') as previous:
            assert int(a['h']) == h
            np.testing.assert_array_equal(a['query_s'], old['s'])
            np.testing.assert_array_equal(a['names'], old['names'])
            np.testing.assert_array_equal(a['query_parent_LJ'], old['L_J'])
            np.testing.assert_array_equal(previous['query_LJ'], old['L_J'])
            np.testing.assert_array_equal(previous['query_s'], old['s'])
            forecasts = {name: old[name] for name in ('B', 'XP', 'T0', 'C_J', 'L_J', 'D', 'R')}
            forecasts['F835'] = previous['forecasts'][1]
            forecasts.update(dict(zip(rules.FINAL, a['forecasts'])))
            hashes = {name: sha256(np.ascontiguousarray(value, dtype='<f8').tobytes()).hexdigest()
                      for name, value in forecasts.items()}
            local = dict(ledger=[], groups=[])
            annual = 'Q' not in block
            t = p.query(frames[tag], old['s'], list(old['names']))['t']
            evaluate(old['names'], old['s'], annual, old['y'], forecasts, t, hashes, local)
            for name in local:
                tables[name].extend(dict(**key, **row) for row in local[name])
            if annual:
                y = old['y']
                scale = 17 * (y > 0).sum(0)
                candidate = metrics(y, forecasts['V'])[0]
                for name in REFS:
                    gain = ((metrics(y, forecasts[name])[0] - candidate) / scale).sum(1)
                    days.extend(dict(**key, control=name, date=str(d), gain=float(v))
                                for d, v in zip(old['s'], gain))
        print(tag, block, h, flush=True)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    frames['days'] = pd.DataFrame(days)
    frames['decision'] = decisions(frames['ledger'], frames['groups'], support)
    assert len(frames['ledger']) == 756
    for name, frame in frames.items():
        data = frame.to_csv(index=False).encode()
        path = OUT / (name + '.csv')
        if check:
            assert path.read_bytes() == data, path
        else:
            with path.open('xb') as stream:
                stream.write(data)
    print('ADMISSION', int(frames['decision'].passed.sum()), '/6; sparse source, no full/2019/OOS')


if __name__ == '__main__':
    if '--release' not in sys.argv:
        raise SystemExit('use --release [--check]; all source/support/replay guards are mandatory')
    run('--check' in sys.argv)
