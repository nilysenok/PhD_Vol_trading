"""K555. Forecast relative costs on the feasible ray and audit the action gap."""
import sys
import subprocess
import numpy as np
import pandas as pd

from . import krug549_551 as mem
from .krug549_551 import K, ROOT, warmup, execute, order, day, prepare, FEATURES

EXTRA = ('unbounded.csv', 'ray.csv')


def preflight():
    mem.preflight()
    subprocess.run([sys.executable, '-m', 'pytest', '-q',
                    'tests/gl3v_gibrid/test_ray552.py', 'tests/gl3v_gibrid/test_grid553.py', 'tests/gl3v_gibrid/test_risk554.py'], check=True)


def design(f, edges):
    if not (np.isfinite(f) & (f > 0)).all():
        raise ValueError('invalid actions')
    diff = f[:, 1:] - f[:, :1]
    a = -diff / f[:, 1:]
    g = np.log(f[:, 1:] / f[:, :1])
    rel = diff / f[:, :1]
    near = abs(rel) < .5
    g[near] = np.log1p(rel[near])
    return g, a, np.column_stack((edges[:, :2], np.log(f[:, 0]), g, a))


def project(d, g, a):
    m = np.max(abs(a), axis=1, keepdims=True)
    b = a / np.where(m > 0, m, 1.)
    numerator = np.sum(b * (d - g), axis=1, keepdims=True)
    denom = np.sum(b * b, axis=1, keepdims=True)
    return g + b * (np.maximum(0., numerator) / np.where(m > 0, denom, 1.))


def weighted(x, y, weight):
    scale = np.sqrt(weight)
    matrix = np.vstack((x * scale[:, None], np.sqrt(22.) * np.eye(x.shape[1])))
    rhs = np.r_[scale * (y - 1.), np.zeros(x.shape[1])]
    q, upper = np.linalg.qr(matrix, mode='reduced')
    if not all(np.isfinite(u).all() for u in (rhs, q, upper)):
        raise ArithmeticError('nonfinite QR')
    result = np.linalg.solve(upper, np.einsum('ij,i->j', q, rhs))
    if not np.isfinite(result).all():
        raise ArithmeticError('nonfinite solution')
    return result


def features(w, fit):
    stats, mu, _ = fit
    return np.column_stack((np.ones(len(w)), order.transform(w, stats) - mu))


def estimate(rows, cut):
    na, ns, c, f, edges, y = mem.stages(rows, cut)
    if min(na, ns) < 22:
        return na, ns, None
    raw = mem.relative_loss(f, y)[:, 1:]
    _, a, w = design(f, edges)
    small, large = mem.ridge(w[:, :2], raw), mem.ridge(w, raw)
    x = features(w, large)
    ratio = y / f[:, 0]
    beta, pg = order.joint(x, ratio)
    if not np.isfinite(pg) or pg > 1.e-9:
        raise ArithmeticError('QLIKE optimum')
    weights = (a*a).sum(1)
    share = weights.max()/weights.sum() if weights.sum() else 0.
    normalized = weights/weights.mean() if weights.sum() else weights
    slopes = np.column_stack([weighted(x, ratio, v)
                              for v in (weights, np.ones(ns), normalized)])
    return na, ns, (c, raw.mean(0), small, large, beta, slopes, share)


def fit(data, cut):
    stat, result = day.fit(data, cut), {}
    for (h, t), rows in mem.mature(data, cut).groupby(['h', 'ticker']):
        p, width, _ = order.controls(rows, h, stat[h].loc[t, 22])
        result[h, t] = p, width, estimate(rows, cut)
    return stat, result


def choose(d):
    return mem.choose(np.column_stack((np.zeros(len(d)), d)))


def scores(f, edges, params):
    _, avg, small, large, beta, slopes, _ = params
    g, a, w = design(f, edges)
    x = features(w, large)
    u = avg + mem.predict(w[:, :2], small)
    e = avg + mem.predict(w, large)
    ratio = np.exp(order.product(x, beta))
    r, equal, norm = np.maximum(0., 1 + np.einsum('ij,jk->ik', x, slopes)).T
    values = (e, project(e, g, a), g+a*ratio[:, None], g+a*r[:, None])
    ids = np.column_stack([choose(d) for d in (*values, u, g+a*equal[:, None],
                                             g+a*norm[:, None])])
    return ids, values, ratio


def adjust(q, h, model, diagnostic=False):
    stat, result = model
    out = mem.frame(q)
    for k in K:
        out[f'u{k}'] = np.nan
    rows, detail = [], []
    for t, block in q.groupby('ticker'):
        d, (na, ns, params) = mem.fallback(block, h, t, stat, result, (0, 0, None))
        out.loc[block.index] = np.repeat(d[:, None], len(out.columns), axis=1)
        ok, x, edges = mem.profile(block)
        ids = np.empty((0, 7), int)
        if params is not None and ok.any():
            ix = block.index[ok]
            f = x * params[0]
            ids, values, ratio = scores(f, edges, params)
            chosen = np.take_along_axis(f, ids, axis=1)
            out.loc[ix, 'v0'] = f[:, mem.choose(np.r_[0., params[1]])]
            for j, k in enumerate(K):
                out.loc[ix, k] = chosen[:, j+1]
                out.loc[ix, f'd{k}'] = chosen[:, 0]
            out.loc[ix, ['u5','u22','u63']] = np.column_stack(
                (chosen[:, 4], f[:, 0]*ratio, chosen[:, 5]))
            if diagnostic:
                detail.append((ix, f, values, chosen[:, 6]))
        for j, k in enumerate(K):
            a = ids[:, j+1]
            rows.append(dict(h=h, ticker=t, k=k, n_a=na, n_s=ns, available=len(a),
                             changed=int((a != ids[:, 0]).sum()), short=int((a == 1).sum()),
                             day=int((a == 2).sum()), max_share=params[-1] if params else 0.))
    return out, detail if diagnostic else rows


def diagnostics(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year, 1, 1)
    model = fit(data, cut)
    z = data[1]
    for h, g in z[(z.date >= cut) & (z.tp.dt.year == year) & (z.y > 0)].groupby('h'):
        out, detail = adjust(g.drop(columns='y'), h, model, True)
        sse = pd.DataFrame(0., index=g.index, columns=['sse_E','sse_P5','sse_P22','sse_P63'])
        forecast = out[0].copy()
        n = 0
        for ix, f, values, norm in detail:
            target = mem.relative_loss(f, g.loc[ix, 'y'].to_numpy())[:, 1:]
            error = np.column_stack([np.sum((v-target)**2, axis=1) for v in values])
            if np.any(error[:, 1] > error[:, 0] + 1.e-10 * np.maximum(1., error[:, 0])):
                raise ArithmeticError('projection')
            sse.loc[ix] = error
            forecast.loc[ix] = norm
            n += len(ix)
        r = g.y/forecast
        yield dict(branch=branch, h=h, n=len(g), available=n,
                   **sse.groupby(g.ticker).mean().mean().to_dict(),
                   q_norm=(r - np.log(r) - 1).groupby(g.ticker).mean().mean())


if __name__ == '__main__':
    from .round_batch import guard
    check = '--check' in sys.argv
    guard(552, check, 552)
    preflight()
    day.early(552, sys.modules[__name__], check)
    early = ROOT/'early_552'
    rows = [r for b in ('full', 'T2019') for r in diagnostics(b)]
    day.save(early/'ray.csv', pd.DataFrame(rows).to_csv(index=False), check)
    prev = pd.read_csv(ROOT/'early_549/validation.csv', float_precision='round_trip')
    got = pd.read_csv(early/'validation.csv', float_precision='round_trip')
    pd.testing.assert_frame_equal(prev[['branch','block','h','k','control','v0']],
                                  got[['branch','block','h','k','control','v0']], check_exact=True)
    u = pd.read_csv(early/'unbounded.csv', float_precision='round_trip')
    np.testing.assert_array_equal(prev.diagonal[prev.k.eq(5)], u.loss[u.k.eq(5)])
