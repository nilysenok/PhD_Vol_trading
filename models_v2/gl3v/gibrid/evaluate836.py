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


def quality_adapter(names, s, annual, y, forecasts, t, hashes, tables):
    # Legacy evaluator reserves suffix V for paired variance wrappers.
    rename = lambda name: 'V836' if name == 'V' else name
    safe = {rename(name): value for name, value in forecasts.items()}
    safe_hash = {rename(name): value for name, value in hashes.items()}
    temporary = dict(ledger=[], groups=[])
    evaluate(names, s, annual, y, safe, t, safe_hash, temporary)
    for key, rows in temporary.items():
        for row in rows:
            if row['rule'] == 'V836':
                row['rule'] = 'V'
        tables[key].extend(rows)


def self_test():
    names = [str(i) for i in range(17)]
    s = np.array(['2015-01-05', '2015-01-06', '2015-01-07'], dtype='datetime64[D]')
    y = .2 + np.arange(51, dtype=float).reshape(3, 17) / 40.
    y[0, 0] = np.nan
    y[1, 2] = 0.
    forecasts = {'B': np.ones((3, 17))}
    forecasts.update({name: np.ones((3, 17)) * level
                      for name, level in zip(rules.FINAL, (.8, .9, 1.1, 1.2, 1.3, 1.4))})
    hashes = {name: sha256(value.astype('<f8').tobytes()).hexdigest()
              for name, value in forecasts.items()}
    rows = dict(ledger=[], groups=[])
    t = np.arange(51).reshape(3, 17) % 2
    quality_adapter(names, s, True, y, forecasts, t, hashes, rows)
    assert [row['rule'] for row in rows['ledger']] == ['B', *rules.FINAL]
    ok = y > 0
    n = ok.sum(0)
    direct = {}
    for row in rows['ledger']:
        name = row['rule']
        forecast = forecasts[name]
        ratio = np.divide(y, forecast, out=np.ones_like(y), where=ok)
        q = ratio - np.log(ratio) - 1.
        e = np.where(ok, y - forecast, 0.)
        expected = dict(loss=float((q.sum(0) / n).mean()),
                        rmse=float(np.sqrt((e ** 2).sum(0) / n).mean()),
                        mae=float((abs(e).sum(0) / n).mean()), n=int(ok.sum()), zeros=int((y == 0).sum()))
        direct[name] = expected['loss']
        for key, value in expected.items():
            np.testing.assert_allclose(row[key], value, atol=1.e-14, rtol=0.)
        assert row['sha256'] == hashes[name]
        for axis in ('ticker', 'month', 't'):
            total = sum(v['dq'] for v in rows['groups'] if v['rule'] == name and v['axis'] == axis)
            if name == 'B':
                np.testing.assert_allclose(total, 0., atol=1.e-14)
            else:
                np.testing.assert_allclose(total, direct[name] - direct['B'], atol=1.e-14)
    print('PASS: all six source names, direct masked M17 QLIKE/RMSE/MAE, groups and original SHA')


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
            quality_adapter(old['names'], old['s'], annual, old['y'], forecasts, t, hashes, local)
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
    if '--self-test' in sys.argv:
        self_test()
    elif '--release' in sys.argv:
        run('--check' in sys.argv)
    else:
        raise SystemExit('use --self-test or --release [--check]')
