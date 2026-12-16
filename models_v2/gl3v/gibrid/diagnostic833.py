"""K836 fixed-issue diagnostics. Never constructs or evaluates a transferred forecast."""
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from .screen591 import ROOT, source
from . import pair591 as p

OUT = ROOT / 'deep_833'


def profile(w, r, q, d):
    W, A, B = w.sum(), np.dot(w, q), np.dot(w, r)
    logratio = np.log1p((A - B) / B)
    ordinary = A - B + np.dot(w, d)
    relative = W * logratio + np.dot(w, d)
    scale = A - B - W * logratio
    direct = np.dot(w, q - np.log(q) - r + np.log(r))
    qn, rn = q * W / A, r * W / B
    norm = np.dot(w, qn - np.log(qn) - rn + np.log(rn))
    np.testing.assert_allclose([ordinary, relative, ordinary],
                               [direct, norm, relative + scale], atol=1.e-11, rtol=0.)
    return dict(W=float(W), n=len(w), ordinary=float(ordinary), profile=float(relative), scale=float(scale))


def derivative(w, b, rho):
    g = np.dot(w, b * (1. - rho))
    H0 = np.dot(w, rho * b ** 2)
    Hlo = np.dot(w, rho * b ** 2 * np.exp(-np.maximum(b, 0.)))
    Hhi = np.dot(w, rho * b ** 2 * np.exp(np.maximum(-b, 0.)))
    assert Hlo <= H0 + 1.e-12 and H0 <= Hhi + 1.e-12 and Hlo >= 0.
    return dict(g=float(g), gain_slope=float(-g), Hlo=float(Hlo), H0=float(H0), Hhi=float(Hhi))


def contrast(w, b, rc, rj):
    W = w.sum()
    fields = {}
    for name, rho in [('C', rc), ('LJ', rj)]:
        fields.update({key + '_' + name: value for key, value in derivative(w, b, rho).items()})
    dr = rc - rj
    mb, md = np.dot(w, b) / W, np.dot(w, dr) / W
    covariance = np.dot(w, (b - mb) * (dr - md)) / W
    gap = np.dot(w, b * dr)
    np.testing.assert_allclose(fields['g_LJ'] - fields['g_C'], gap, rtol=0., atol=1.e-11)
    np.testing.assert_allclose(W * (covariance + mb * md), gap, rtol=0., atol=1.e-11)
    tau = 1.e-12 * max(1., np.dot(w, abs(b) * (1 + rj)))
    status = 'nonimproving_positive_ray' if fields['g_LJ'] > tau else (
        'negative_derivative_only' if fields['g_LJ'] < -tau else 'numeric_uncertain')
    fields.update(W=float(W), n=len(w), mean_b=float(mb), mean_delta_rho=float(md),
                  covariance=float(covariance), covariance_contribution=float(W * covariance),
                  mean_contribution=float(W * mb * md), gap=float(gap), tau=float(tau), status=status)
    return fields


def self_test():
    w = np.array([.1, .2, .3, .4])
    r = np.array([.2, 1., 3., 1.5])
    b = np.array([-.3, .4, .1, -.2])
    q = r * np.exp(-b)
    result = profile(w, r, q, b)
    zero = profile(w, r, r, np.zeros(4))
    assert abs(zero['ordinary']) < 1.e-14
    constant = profile(w, r, r * np.exp(-.4), np.full(4, .4))
    assert abs(constant['profile']) < 1.e-14
    first = derivative(w, b, r)
    def synthetic(a):
        return np.dot(w, r * np.expm1(-a * b) + a * b)
    eps = 1.e-4
    np.testing.assert_allclose((synthetic(eps) - synthetic(-eps)) / (2 * eps), first['g'], atol=1.e-9)
    np.testing.assert_allclose((synthetic(eps) + synthetic(-eps)) / eps ** 2, first['H0'], atol=1.e-8)
    for alpha in np.linspace(0, 1, 21):
        h = np.dot(w, r * b ** 2 * np.exp(-alpha * b))
        assert first['Hlo'] <= h + 1.e-14 and h <= first['Hhi'] + 1.e-14
    contrast(w, b, r, r * np.array([1., 2., .5, 1.5]))
    np.testing.assert_allclose(result['ordinary'], result['profile'] + result['scale'])
    print('PASS: weighted profile, common scale, synthetic derivatives, curvature bounds, covariance')


def run(check):
    repo = ROOT.parents[2]
    card = ROOT / 'kartochki/K836_krug833.md'
    assert subprocess.check_output(['git', 'show', 'HEAD:' + str(card.relative_to(repo))], cwd=repo) == card.read_bytes()
    for path in ('review_831/validation.json', 'review_831/input_validation.json',
                 'review_831/quality_validation.json', 'revision_831/anchor_audit.json'):
        assert json.loads((ROOT / path).read_text())['passed'], path
    ledger = pd.read_csv(ROOT / 'deep_831/ledger.csv', dtype={'block': str})
    ledger = ledger.set_index(['branch', 'block', 'h', 'rule']).loss
    profiles, gradients, totals, derivative_totals = [], [], [], []
    exact = []
    panels = {tag: source(f'{year}-12-31') for tag, year in [('full', 2016), ('T2019', 2018)]}
    for path in sorted((ROOT / 'early_831').glob('*.npz')):
        tag, block, h = path.stem.split('_')
        h = int(h)
        key = dict(branch=tag, block=block, h=h)
        with np.load(path) as a, np.load(ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old:
            for k, old_k in [('query_s', 's'), ('names', 'names'), ('query_B', 'B'), ('query_LJ', 'L_J')]:
                np.testing.assert_array_equal(a[k], old[old_k])
            end = pd.Period(block, freq='Q' if 'Q' in block else 'Y').end_time
            panel = panels[tag][panels[tag].date <= end]
            y, v = p.labels(panel, old['s'], list(old['names']), h)
            np.testing.assert_array_equal(y, old['y'])
            ok = y > 0
            n = ok.sum(0)
            assert n.min() > 0
            weight = np.broadcast_to(1. / (17 * n), y.shape)[ok]
            np.testing.assert_allclose(weight.sum(), 1., atol=1.e-14)
            rj = y[ok] / old['L_J'][ok]
            rc = y[ok] / a['forecasts'][0][ok]
            b = np.log(a['forecasts'][1][ok] / a['forecasts'][0][ok])
            source_delta = np.dot(weight, rc * np.expm1(-b) + b)
            expected = ledger.loc[tag, block, h, 'F'] - ledger.loc[tag, block, h, 'C']
            np.testing.assert_allclose(source_delta, expected, atol=1.e-11, rtol=0.)
            exact.append(dict(**key, source_delta=float(source_delta), known_delta=float(expected),
                              error=float(source_delta - expected)))
            clocks = dict(s=np.broadcast_to(old['s'][:, None], y.shape)[ok], v=v[ok])
            for clock, dates in clocks.items():
                if np.isnat(dates).any():
                    raise ValueError('positive target without a target date')
                masks = [(str(day), dates == day) for day in np.unique(dates)]
                g0 = len(gradients)
                for date, take in masks:
                    gradients.append(dict(**key, grouping=clock, date=date,
                                          **contrast(weight[take], b[take], rc[take], rj[take])))
                aggregate = contrast(weight, b, rc, rj)
                local = gradients[g0:]
                for field in ('g_C', 'g_LJ', 'Hlo_C', 'H0_C', 'Hhi_C', 'Hlo_LJ', 'H0_LJ', 'Hhi_LJ', 'gap'):
                    np.testing.assert_allclose(sum(r[field] for r in local), aggregate[field], atol=1.e-11, rtol=0.)
                values = np.array([row['g_LJ'] for row in local])
                worst = int(np.argmax(abs(values)))
                aggregate.update(largest_abs_date=local[worst]['date'], largest_abs_g=float(values[worst]),
                                 g_without_largest_abs=float(aggregate['g_LJ'] - values[worst]))
                derivative_totals.append(dict(**key, grouping=clock, **aggregate))
                for rule, g in zip('CFSM', a['forecasts']):
                    q = y[ok] / g[ok]
                    d = np.log(g[ok] / old['L_J'][ok])
                    rows = []
                    for date, take in masks:
                        row = dict(**key, grouping=clock, rule=rule, date=date,
                                   **profile(weight[take], rj[take], q[take], d[take]))
                        rows.append(row)
                        profiles.append(row)
                    total = {field: sum(row[field] for row in rows) for field in ('ordinary', 'profile', 'scale')}
                    expected = ledger.loc[tag, block, h, rule] - ledger.loc[tag, block, h, 'L_J']
                    np.testing.assert_allclose(total['ordinary'], expected, atol=1.e-11, rtol=0.)
                    totals.append(dict(**key, grouping=clock, rule=rule, **total))
        print(tag, block, h, flush=True)
    frames = dict(profile_days=pd.DataFrame(profiles), profile_totals=pd.DataFrame(totals),
                  derivative_days=pd.DataFrame(gradients), derivative_totals=pd.DataFrame(derivative_totals),
                  exactchecks=pd.DataFrame(exact))
    OUT.mkdir(exist_ok=True)
    for name, frame in frames.items():
        data = frame.to_csv(index=False).encode()
        path = OUT / (name + '.csv')
        if check:
            assert path.read_bytes() == data, path
        else:
            with path.open('xb') as stream:
                stream.write(data)
    print('PASS: fixed profile/scale, source identity, derivatives and covariance; no transferred issue/loss')


if __name__ == '__main__':
    self_test() if '--self-test' in sys.argv else run('--check' in sys.argv)
