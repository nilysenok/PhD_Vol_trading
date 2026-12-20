"""Reconcile and decompose archived DEV h1 controls. No model evaluation or fitting."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from ...series_844_883 import run
from .bound import synthetic, partition, clock, q

HERE = Path(__file__).resolve().parent
D, J = 'DYN842_D', 'DYN842_J'
CONTROLS = run.score.CONTROLS
FOCUS = (J, 'XP', 'L_J')
EPS = run.score.EPS


def blocks():
    _, exposure, *rest = run.preflight()
    ledger, personal = run.score.controls(run.OLD)
    proof = run.OLD.parents[1] / 'early_842_independent_trained54_polish2/FORECAST_VALIDATION.json'
    receipt = json.loads((run.OLD / 'QUALITY_RECEIPT.json').read_text())
    assert run.ref.digest(proof) == receipt['independent_proofs']['independent_forecast']
    validation = json.loads(proof.read_text())
    root = run.OLD.parents[1] / 'early_842_forecasts_polish2'
    manifest = root / 'FORECAST_RECEIPT.json'
    assert validation['passed'] and validation['independent_training_performed']
    assert run.ref.digest(manifest) == validation['forecast_receipt_sha256']
    files = json.loads(manifest.read_text())['files']
    for key, meta in run.schedule().items():
        if meta['h'] != 1:
            continue
        endpoint = {'full': 2016, 'T2019': 2018}[meta['tag']]
        assert meta['end'] <= np.datetime64(f'{endpoint}-12-31')
        rec = exposure[key]
        x, s, y, v = run.read(key, meta, rec, *rest)
        path = root / 'native' / (key + '.npz')
        assert run.ref.digest(path) == files[key]['sha256']
        with np.load(path, allow_pickle=False) as data:
            for field, value in dict(**meta, s=s, names=run.NAMES, rules=(D, J)).items():
                np.testing.assert_array_equal(data[field], value)
            x[D], x[J] = data['forecasts']
        assert tuple(x) == ('B', *CONTROLS)
        for name in (D, J):
            f = x[name]
            assert f.shape == y.shape and np.isfinite(f).all() and (f > 0).all()
            assert run.io.values_hash(f) == rec['forecasts_sha256'][name]
        valid = y > 0
        w = valid / (17 * valid.sum(axis=0))
        by_name = {}
        for name, f in x.items():
            by_name[name] = 17 * (w * q(np.where(valid, y/f, 1))).sum(axis=0)
            assert abs(by_name[name].mean() - ledger[key][name][0]) < 1e-11
            if 'Q' not in meta['block']:
                prior = [17 * personal[key][name, label] for label in run.NAMES]
                np.testing.assert_allclose(by_name[name] - by_name['B'], prior, atol=1e-11, rtol=0)
        limit = np.minimum.reduce([by_name[c] for c in CONTROLS])
        best = min(ledger[key][c][0] for c in CONTROLS)
        common = dict(until=endpoint, block=meta['block'])
        hashes = {c: rec['forecasts_sha256'][c] for c in CONTROLS}
        yield common, x, s, y, v, w, by_name, limit, best, hashes


def summary(x, s, y, v, w, state, c, daily):
    d, f = x[D], x[c]
    ok = y > 0
    rc, rd = (np.where(ok, y/z, 1) for z in (f, d))
    shift = np.log(d/f)
    gain = w * (q(rc) - q(rd))
    linear = w * (rc - 1) * shift
    cost = w * rc * (np.expm1(-shift) + shift)
    np.testing.assert_allclose(gain, linear - cost, rtol=0, atol=1e-13)
    mass = w.sum(axis=1)
    def scale(r):
        rbar = np.divide((w*r).sum(axis=1), mass, where=mass > 0, out=np.ones_like(mass))
        return mass*q(rbar), rbar
    lc, mc = scale(rc)
    ld, md = scale(rd)
    level = lc - ld
    profile = (w * (q(rc / mc[:, None]) - q(rd / md[:, None]))).sum(axis=1)
    origin = gain.sum(axis=1)
    np.testing.assert_allclose(level + profile, origin, rtol=0, atol=1e-12)
    dates, k = np.unique(v[ok], return_inverse=True)
    target = np.bincount(k.ravel(), weights=gain[ok])
    names = gain.sum(axis=0)
    total = gain.sum()
    assert abs(target.sum() - total) < 1e-12
    if daily is not None:
        for i, dt in enumerate(dates):
            indices = np.flatnonzero(np.any((v == dt) & ok, axis=1))
            daily.append(dict(control=c, target=dt, gain=target[i],
                              origins='/'.join(str(t) for t in s[indices]),
                              states='/'.join(str(st) for st in state[indices])))
    data = dict(gain=total, level=level.sum(), profile=profile.sum(), linear=linear.sum(),
                curvature=cost.sum(), up_mass=w[d > f].sum(), up=gain[d > f].sum(),
                down=gain[d < f].sum(), up_cost=-gain[(d > f) & (gain < 0)].sum(),
                down_cost=-gain[(d < f) & (gain < 0)].sum(), low=gain[rc <= 1].sum(),
                mid=gain[(rc > 1) & (rc <= 2)].sum(), tail=gain[rc > 2].sum(),
                target_wins=(target > 0).sum(), targets=len(target),
                best_target=dates[target.argmax()], best_gain=target.max(),
                worst_target=dates[target.argmin()], worst_gain=target.min(),
                best_origin=s[origin.argmax()], worst_origin=s[origin.argmin()],
                rest5_origin=total-np.sort(origin)[-5:].sum(), rest5=total-np.sort(target)[-5:].sum(),
                rest3_names=total-np.sort(names)[-3:].sum(), names=(17*names > EPS).sum())
    for i, tag in enumerate(('cold', 'normal', 'high')):
        mask = state == i
        data[tag + '_days'] = mask.sum()
        data[tag + '_mass'] = mass[mask].sum()
        data[tag] = origin[mask].sum()
        data[tag + '_level'] = level[mask].sum()
        data[tag + '_tail'] = gain[mask][rc[mask] > 2].sum()
    assert abs(data['cold'] + data['normal'] + data['high'] - total) < 1e-12
    assert abs(data['low'] + data['mid'] + data['tail'] - total) < 1e-12
    assert abs(data['down'] + data['up'] - total) < 1e-12
    return data


def write_check(name, rows):
    path = HERE / (name + '.csv')
    body = pd.DataFrame(rows).to_csv(index=False, float_format='%.14g')
    if sys.argv[1:] == ['--write']:
        with path.open('x') as out:
            out.write(body)
    assert path.read_text() == body, name


def main():
    synthetic()
    analyses, contrasts, personal, daily = [], [], [], []
    signatures = {c: [] for c in CONTROLS}
    for common, x, s, y, v, w, by_name, limit, best, hashes in blocks():
        state = clock(x[D])
        r = np.where(y > 0, y/x[D], 1)
        baseline = by_name[D].mean()
        modes = dict(block=np.zeros(len(y), int), state=state, morning=np.arange(len(y)))
        last = baseline
        for mode, groups in modes.items():
            result = partition(r, w, groups, limit)
            assert result['floor'] <= last + 1e-11
            last = result['floor']
            gap = last - best
            assert abs(gap + EPS) > 1e-11
            analyses.append(dict(**common, mode=mode, D=baseline, best=best,
                                 distinct=len(set(hashes.values())), **result,
                                 gap=gap, possible=int(gap < -EPS)))
        annual = 'Q' not in common['block']
        for c in CONTROLS:
            signatures[c].append(hashes[c])
            if c == D:
                continue
            data = summary(x, s, y, v, w, state, c, daily if annual and c in FOCUS else None)
            assert abs(data['gain'] - (by_name[c].mean() - baseline)) < 1e-11
            contrasts.append(dict(**common, control=c, **data))
        if annual:
            for j, ticker in enumerate(run.NAMES):
                deltas = {c: by_name[c][j] - by_name[D][j] for c in CONTROLS if c != D}
                personal.append(dict(**common, ticker=ticker, loss=by_name[D][j],
                                     best_other=min(deltas.values()), **deltas))
    assert (len(analyses), len(contrasts), len(personal)) == (54, 432, 34)
    for name, rows in zip(('bounds', 'contrasts', 'names', 'days'), (analyses, contrasts, personal, daily)):
        write_check(name, rows)
    print('PASS bounds=54 clocks=18')
    print('PASS contrasts=432 replay', 'distinct=', len(set(map(tuple, signatures.values()))),
          'max_error=', max(a['error'] for a in analyses))


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in ([], ['--write']):
        raise SystemExit('Use --write only for initial capture, otherwise no arguments')
    main()
