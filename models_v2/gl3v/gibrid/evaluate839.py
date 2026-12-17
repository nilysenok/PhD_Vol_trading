"""K842 guarded quality of frozen private weekly-source forecasts."""
import json
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT, source, evaluate, metrics
from . import pair591 as p

RULES = ('C', 'I', 'S', 'K')

DIR = ROOT / 'early_839'
OUT = ROOT / 'deep_839'
REFS = ('XP', 'T0', 'C_J', 'L_J', 'D', 'R', 'F835', 'V837', 'N838', 'A838', 'K838', 'C', 'I', 'K')


def quality_adapter(names, s, annual, y, forecasts, t, hashes, tables):
    # None of the K842 rule names ends in reserved legacy suffix V.
    evaluate(names, s, annual, y, forecasts, t, hashes, tables)


def self_test():
    names = [str(i) for i in range(17)]
    s = np.array(['2015-01-05', '2015-01-06', '2015-01-07'], dtype='datetime64[D]')
    y = .2 + np.arange(51, dtype=float).reshape(3, 17) / 40.
    y[0, 0] = np.nan
    y[1, 2] = 0.
    forecasts = {name: np.full((3, 17), 1.+i/100.) for i, name in enumerate(('B', 'XP', 'T0', 'C_J', 'L_J', 'D', 'R', 'F835', 'V837', 'N838', 'A838', 'K838'))}
    forecasts.update({name: np.ones((3, 17)) * level
                      for name, level in zip(RULES, (.8, .9, 1.1, 1.2))})
    hashes = {name: sha256(value.astype('<f8').tobytes()).hexdigest()
              for name, value in forecasts.items()}
    rows = dict(ledger=[], groups=[])
    t = np.arange(51).reshape(3, 17) % 2
    quality_adapter(names, s, True, y, forecasts, t, hashes, rows)
    assert [row['rule'] for row in rows['ledger']] == [*forecasts] and len(rows['ledger']) == 16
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
    print('PASS: all16 K842 names, direct masked M17 QLIKE/RMSE/MAE, groups and original SHA')


def decisions(ledger, groups, support):
    rows = []
    for (tag, h), sub in ledger.groupby(['branch', 'h']):
        flags = support[(support.branch == tag) & (support.h == h)].set_index('block').active.astype(bool)
        q = sub.pivot(index='block', columns='rule', values='loss')
        win = flags & (q['S'] + 1.e-12 < q[list(REFS)].min(1))
        for field in ('mae', 'rmse'):
            a = sub.pivot(index='block', columns='rule', values=field)
            win &= (a['S'] <= a.XP) & (a['S'] <= a.L_J)
        name_rows = groups[(groups.branch == tag) & (groups.h == h) & (groups.axis == 'ticker')]
        a = name_rows.pivot(index='key', columns='rule', values='dq')
        n = int((a['S'] + 1.e-12 < a[list(REFS)].min(1)).sum())
        quarterly = win.index.str.contains('Q')
        wins, outer = int(win[quarterly].sum()), int(win[~quarterly].item())
        rows.append(dict(branch=tag, h=h, rule='S', quarters=wins, total_quarters=int(quarterly.sum()),
                         outer=outer, names=n,
                         passed=int(wins * 4 >= int(quarterly.sum()) * 3 and outer and n >= 9)))
    return pd.DataFrame(rows)


def run(check):
    from .input839 import guard, frozen
    guard(caller=__file__)
    frozen(Path(__file__).resolve())
    frozen(ROOT / 'review_839/fit_validation.json')
    for name in ('manifest.json', 'gate.csv', 'support.csv'):
        frozen(DIR / name)
    source835 = json.loads((ROOT / 'early_837/manifest.json').read_text())
    prior = json.loads((ROOT / 'review_837/validation.json').read_text())
    old837_hashes = {row['file']: row['sha256'] for row in prior['artifacts']}
    if not check:
        assert not list(OUT.glob('*.csv')), 'existing quality CSV must stop release before current Y'
    review = json.loads((ROOT / 'review_839/fit_validation.json').read_text())
    assert review['passed'] and review['files'] == 54, 'independent end-to-end replay required'
    assert all(review[k] is True for k in ('raw_S01_selected_targets', 'canonical_h_anchor', 'decoded_decimal_certified', 'C_immutable_bitwise'))
    assert review['solvers'] == 96 and review['forecast_values'] == 308040
    assert review['currentY'] is False and review['quality'] is False
    assert review['personal'] == 918 and len(review['gates']) == 6
    assert all(row['passed'] == 1 for row in review['gates'])
    assert len(review['artifacts']) == 54
    gate = pd.read_csv(DIR / 'gate.csv')
    assert len(gate) == 6 and gate.passed.eq(1).all(), 'support required before current y'
    support = pd.read_csv(DIR / 'support.csv', dtype={'block': str})
    expected = []
    for tag, year in [('full', 2016), ('T2019', 2018)]:
        blocks = [f'{y}Q{q}' for y in range(2015, year) for q in (1, 2, 3, 4)] + [str(year)]
        expected.extend(f'{tag}_{block}_{h}.npz' for block in blocks for h in (1, 5, 22))
    assert {path.name for path in DIR.glob('*.npz')} == set(expected)
    assert {artifact['file'] for artifact in review['artifacts']} == set(expected)
    old838 = json.loads((ROOT / 'review_838/fit_validation.json').read_text())
    old838_hashes = {row['file']: row['sha256'] for row in old838['artifacts']}
    frozen(ROOT / 'review_838/fit_validation.json')
    for artifact in review['artifacts']:
        assert sha256((DIR / artifact['file']).read_bytes()).hexdigest() == artifact['sha256']
        old_path = ROOT / 'early_835' / artifact['file']
        assert sha256(old_path.read_bytes()).hexdigest() == source835['native_source'][old_path.stem]
        assert sha256((ROOT / 'early_837' / artifact['file']).read_bytes()).hexdigest() == old837_hashes[artifact['file']]
        assert sha256((ROOT / 'early_838' / artifact['file']).read_bytes()).hexdigest() == old838_hashes[artifact['file']]
        canonical = ROOT / 'early_828' / ('evaluate_'+artifact['file'])
        frozen(canonical)
    paths = [DIR / name for name in sorted(expected)]
    assert len(paths) == 54
    tables, days = dict(ledger=[], groups=[]), []
    OUT.mkdir(exist_ok=True)
    frames = {tag: source(f'{year}-12-31') for tag, year in [('full', 2016), ('T2019', 2018)]}
    for path in paths:
        tag, block, h = path.stem.split('_')
        h = int(h)
        key = dict(branch=tag, block=block, h=h)
        with np.load(path) as a, np.load(ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old, np.load(
                ROOT / 'early_835' / f'{tag}_{block}_{h}.npz') as previous, np.load(
                ROOT / 'early_837' / f'{tag}_{block}_{h}.npz') as kernel837, np.load(
                ROOT / 'early_838' / f'{tag}_{block}_{h}.npz') as shared838:
            assert int(a['h']) == h
            np.testing.assert_array_equal(a['query_s'], old['s'])
            np.testing.assert_array_equal(a['names'], old['names'])
            np.testing.assert_array_equal(a['query_LJ'], old['L_J'])
            np.testing.assert_array_equal(previous['query_LJ'], old['L_J'])
            np.testing.assert_array_equal(previous['query_s'], old['s'])
            forecasts = {name: old[name] for name in ('B', 'XP', 'T0', 'C_J', 'L_J', 'D', 'R')}
            forecasts['F835'] = previous['forecasts'][1]
            np.testing.assert_array_equal(kernel837['query_s'], old['s'])
            np.testing.assert_array_equal(kernel837['query_LJ'], old['L_J'])
            forecasts['V837'] = kernel837['forecasts'][2]
            np.testing.assert_array_equal(shared838['query_s'], old['s'])
            np.testing.assert_array_equal(shared838['query_LJ'], old['L_J'])
            np.testing.assert_array_equal(a['forecasts'][0], shared838['forecasts'][2])
            forecasts.update({name: shared838['forecasts'][k] for name, k in (('N838', 0), ('A838', 1), ('K838', 3))})
            forecasts.update(dict(zip(RULES, a['forecasts'])))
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
                candidate = metrics(y, forecasts['S'])[0]
                for name in REFS:
                    gain = ((metrics(y, forecasts[name])[0] - candidate) / scale).sum(1)
                    days.extend(dict(**key, control=name, date=str(d), gain=float(v))
                                for d, v in zip(old['s'], gain))
        print(tag, block, h, flush=True)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    frames['days'] = pd.DataFrame(days)
    frames['decision'] = decisions(frames['ledger'], frames['groups'], support)
    assert len(frames['ledger']) == 864
    for name, frame in frames.items():
        data = frame.to_csv(index=False).encode()
        path = OUT / (name + '.csv')
        if check:
            assert path.read_bytes() == data, path
        else:
            with path.open('xb') as stream:
                stream.write(data)
    print('ADMISSION', int(frames['decision'].passed.sum()), '/6; weekly source, no full/2019/OOS')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    elif '--release' in sys.argv:
        run('--check' in sys.argv)
    else:
        raise SystemExit('use --self-test or --release [--check]')
