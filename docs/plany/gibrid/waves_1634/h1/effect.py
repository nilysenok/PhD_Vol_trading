"""Decompose exactly four hash-matched historical h1 releases with no fitting."""
import csv
import os
from pathlib import Path
import numpy as np
from .. import bank, wave3
from .bound import q

ROOT = bank.HERE
OLD = ROOT / 'results2'
RECEIPT = '7c5be67d59d81312d60c9d8ed6a9ac6b5f907a6ba9061c8175a103aabbbfa67f'
CASES = {'1724': 23, '1726': 24}


def inputs():
    assert bank.ref.digest(OLD/'RECEIPT.json') == RECEIPT
    receipt = bank.read(OLD/'RECEIPT.json')
    assert receipt['completed'] and receipt['counter_after'] == 278201
    for name in ('INTENT.json', 'LOCK.json', 'TRAIN.json', 'ledger.csv', 'decision.csv'):
        assert bank.ref.digest(OLD/name) == receipt['outputs'][name]
    manifest = bank.read(OLD/'INTENT.json')['code']
    for name in ('cards2.csv', 'SEAL.json', 'bank.py', 'wave3.py'):
        assert bank.ref.digest(ROOT/name) == manifest[name]
    assert bank.ref.digest(ROOT/'PATH.json') == '0e14015a3de90db162f68a9366540fdb56b71fc2bd0dcabde3f0f49dea72ee96'
    assert bank.ref.digest(ROOT/'pathdata.py') == '971e5855433ba12e57a7fa45ba5f133c3272ee39411038143e623ca1dd5fdb3c'
    with (ROOT/'cards2.csv').open() as stream:
        cards = {i: (group, int(j), f) for i, group, j, f in list(csv.reader(stream))[1:] if i in CASES}
    assert cards == {i: ('3', j, '2') for i, j in CASES.items()}
    with (OLD/'ledger.csv').open() as stream:
        annual = [r for r in csv.DictReader(stream) if r['h'] == '1' and r['block'] in ('2016', '2018')]
    assert [r['round'] for r in annual if r['block'] == '2018' and int(r['q_ok'])] == list(CASES)
    lock = bank.read(OLD/'LOCK.json')
    trained = bank.read(OLD/'TRAIN.json')
    cached = bank.restore(Path(os.environ['GIBRID_CACHE']))
    assert bank.N[23:] == ('DYN842_D', 'DYN842_J')
    for row in annual:
        n, year = row['round'], row['block']
        if n not in CASES:
            continue
        key = f"{row['branch']}_{year}_1"
        assert key in ('full_2016_1', 'T2019_2018_1')
        x = cached[key]
        coef = np.array(trained[key][n]['coef'])
        assert coef.shape == (55,) and np.isfinite(coef).all()
        a, z, group = wave3.design(x, 1, CASES[n], 2)
        b = coef[4 + group*17 + np.arange(17)]
        issued = a*np.exp(z*b)
        assert bank.io.values_hash(issued) == lock[key]['forecasts'][n]
        assert bank.io.values_hash(x['y']) == lock[key]['labels']
        drop, alt = (wave3.lag(x['s'], flag)[2] - np.tanh(1.) > 1e-10 for flag in (False, True))
        np.testing.assert_array_equal(drop, alt)
        np.testing.assert_array_equal(group, drop.astype(int)+(z > 1e-10))
        yield row, x, issued, drop, z, b


def decompose(row, x, issued, drop, z, b):
    y, v, d, k = x['y'], x['v'], x['V'][23], x['K']
    valid = y > 0
    assert valid.sum() == int(row['n'])
    w = valid / (17*valid.sum(axis=0))
    mass = w.sum(axis=1)

    def loss(f):
        ratio = np.where(valid, y/f, 1.)
        mean = np.divide((ratio*w).sum(axis=1), mass, where=mass>0, out=np.ones_like(mass))
        return q(ratio)*w, mass*q(mean), q(ratio/mean[:, None])*w

    ld, sd, pd = loss(d)
    lf, sf, pf = loss(issued)
    lk, sk, pk = loss(k)
    gain = ld-lf
    increment = lk-lf
    u = np.log(issued/d)
    check = -w*(np.where(valid, y/d, 1.)*np.expm1(-u) + u)
    np.testing.assert_allclose(check, gain, rtol=0, atol=1e-13)
    np.testing.assert_allclose(gain.sum(axis=1), sd-sf+(pd-pf).sum(axis=1), atol=1e-13, rtol=0)
    assert abs(lf.sum()-float(row['loss'])) < 1e-11
    assert abs(ld.sum() - {'2016': .34788085042651, '2018': .36586154876588}[row['block']]) < 1e-11
    assert row['best_control'] == ('DYN842_D' if row['block'] == '2018' else 'S840')
    assert abs(float(row['gap']) - (lf.sum()-loss(x['V'][bank.N.index(row['best_control'])])[0].sum())) < 1e-11
    dates, idx = np.unique(v[valid], return_inverse=True)
    daily = np.bincount(idx.ravel(), weights=gain[valid])
    order = np.argsort(-daily)
    assert abs(daily.sum()-gain.sum()) < 1e-12
    print(row['round'], row['block'], 'D, K, issued', ld.sum(), lk.sum(), lf.sum())
    print('gain, level, profile, names, dates', gain.sum(), (sd-sf).sum(), (pd-pf).sum(),
          int((17*gain.sum(axis=0)>1e-12).sum()), int((daily>0).sum()), len(daily))
    print('best, rest1, rest5, worst', dates[order[0]], daily[order[0]], daily[order[1:]].sum(),
          daily[order[5:]].sum(), dates[order[-1]], daily[order[-1]])
    print('vs K, level, profile', increment.sum(), (sk-sf).sum(), (pk-pf).sum())
    raw = y[valid]/issued[valid]
    total = sum((raw-1-np.log(raw))*w[valid])
    assert abs(total-lf.sum()) < 1e-11
    print('top 5', dates[order[:5]], 'vs D without top 3 names', np.sort(gain.sum(0))[:-3].sum())
    print('vs D for issued < D, >= D', gain[issued < d].sum(), gain[issued >= d].sum())
    for name, mask in [('drop', drop), ('other', ~drop)]:
        print(name, 'n, mass, vs D, vs K, issued below D mass', (valid & mask).sum(),
              w[mask].sum(), gain[mask].sum(), increment[mask].sum(), w[mask & (issued<d)].sum())
        for plus in (False, True):
            take = mask & ((z > 1e-10) == plus) & valid
            if take.any():
                print(name, 'positive z', plus, 'mass, mean coef, vs D, vs K', w[take].sum(),
                      np.average(b[take], weights=w[take]), gain[take].sum(), increment[take].sum())
    if row['block'] == '2018':
        pair = valid & np.isin(v, np.array(['2018-04-09', '2018-04-10'], dtype='datetime64[D]'))
        print('Apr 9+10 vs K, share, rest, vs D', increment[pair].sum(),
              increment[pair].sum()/increment.sum(), increment[~pair].sum(), gain[pair].sum())
        for day in ['2018-04-09', '2018-04-10', '2018-04-11', '2018-04-12']:
            take = valid & (v == np.datetime64(day))
            print(day, 'drop n, vs D, vs K', drop[take].sum(), gain[take].sum(), increment[take].sum())


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Requires assertions')
    checked = set()
    for args in inputs():
        decompose(*args)
        checked.add((args[0]['round'], args[0]['block']))
    assert checked == {(n, year) for n in CASES for year in ('2016', '2018')}
    print('PASS 4 LOCK / TRAIN / ledger / drawdown flags')
