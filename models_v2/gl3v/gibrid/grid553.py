"""K556. Perturb only the measurement used for selecting a memory."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug549_551 as mem
from .krug549_551 import K, ROOT, KEY, day, order

EXTRA = ('unbounded.csv', 'phase.csv')
GRID = ['q_even', 'q_odd', 'q_gap', 'q_concentration', 'q_old', 'q_mid']
FEATURES = mem.FEATURES + GRID


def grids(bars):
    """The first return belongs to the boundary, never to an intraday pair."""
    total = day.audit.decompose(bars)
    date = bars.timestamp.dt.normalize()
    j = bars.groupby(date).cumcount()
    step = bars.timestamp.diff().eq(pd.Timedelta(minutes=10))
    valid = (j.eq(0) | step).groupby(date).all() & j.groupby(date).max().ge(3)
    r = np.log(bars.close/bars.close.shift()).where(j > 0, 0.)
    q = pd.DataFrame(index=total.index)
    for phase, name in enumerate(GRID[:2]):
        # A leading singleton in phase 1 is assigned to group -1.
        summed = r[j > 0].groupby([date, (j-1-phase)//2]).sum()
        q[name] = total.boundary + (summed**2).groupby(level=0).sum()
    d = total.total.where(total.total.gt(0))
    q['q_gap'] = abs(q.q_even-q.q_odd)/d
    q['q_concentration'] = (total.boundary**2+(r**4).groupby(date).sum())/(d*d)
    valid.iloc[0] = False
    return q.where(valid, axis=0)


def augment(x, profiles):
    result = x.copy()
    result[GRID] = np.nan
    for t, g in x.groupby('ticker'):
        q = profiles[t]
        if not q.index.equals(pd.Index(g.date)):
            raise ValueError('A522 calendar')
        values = q.shift().copy()
        levels = g.rv.where(g.rv.gt(0) & ~g.broken)
        values['q_old'] = levels.shift(23).to_numpy()
        values['q_mid'] = levels.shift(2).rolling(21).mean().to_numpy()
        result.loc[g.index, GRID] = values[GRID].to_numpy()
    return result


@lru_cache(None)
def prepare(end):
    x, z, _ = mem.prepare(end)
    audit = day.audit
    ref = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    profiles = {}
    for t in x.ticker.unique():
        bars = audit.read(t, end)
        if audit.digest(bars) != ref.loc[(end,t),'sha256']:
            raise ValueError('A522 bars')
        profiles[t] = grids(bars)
    x = augment(x, profiles)
    return x, z.merge(x[KEY+GRID], on=KEY, how='left', validate='many_to_one'), None


def learn(g, loss):
    return loss.mean(0), mem.ridge(g[['change22','center22']].to_numpy(), loss)


def evaluate(g, params):
    mean, model = params
    return mean + mem.predict(g[['change22','center22']].to_numpy(), model)


def usable(g):
    return np.isfinite(g[GRID].to_numpy()).all(1)


def sensitivity(g, params):
    mean, model = params
    scores = evaluate(g, params)
    first, second = np.sort(scores, axis=1)[:, :2].T
    q0, q1, gap, concentration, old, mid = g[GRID].to_numpy().T

    def phase(q):
        return mean + mem.predict(mem.incoming(q, old, mid)[:, :2], model)

    left, right = phase(q0), phase(q1)
    unstable = mem.choose(left) != mem.choose(right)
    features = np.column_stack((second-first, gap, concentration, unstable))
    return features, mem.choose((left+right)/2), mem.choose(phase((q0+q1)/2))


def regret_models(rows, loss, pre, post):
    if min(pre.sum(), post.sum()) < 22:
        return None
    p = learn(rows.loc[pre], loss[pre])
    recent = rows.loc[post]
    scores = evaluate(recent, p)
    e = loss[post]
    y = (e[np.arange(len(e)), mem.choose(scores)] - e[:, mem.choose(p[0])])[:,None]
    w = sensitivity(recent, p)[0]
    return y.mean(), mem.ridge(w, y), mem.ridge(w[:, :3], y)


def estimate(g, cut):
    na, ns, c, f, _, y = mem.stages(g, cut)
    rows = g.loc[mem.profile(g)[0] & g.date.ge(cut-pd.Timedelta(days=126))]
    if ns != len(rows):
        raise ValueError('S')
    eta = cut-pd.Timedelta(days=63)
    mask = usable(rows)
    pre, post = rows.tp.lt(eta).to_numpy(), rows.date.ge(eta).to_numpy() & mask
    counts = na, ns, int(pre.sum()), int(post.sum())
    if min(na, ns) < 22:
        return counts, None
    loss = mem.relative_loss(f, y)
    params = learn(rows, loss)
    threshold = -np.inf
    if mask.any():
        w = sensitivity(rows.loc[mask], params)[0]
        k = int(w[:, 3].sum())
        if k:
            threshold = np.partition(w[:, 0], k-1)[k-1]
    return counts, (c, params, threshold, regret_models(rows, loss, pre, post))


def fit(data, cut):
    stat, result = day.fit(data, cut), {}
    for (h, t), g in mem.mature(data, cut).groupby(['h','ticker']):
        p, width, _ = order.controls(g, h, stat[h].loc[t, 22])
        result[h, t] = p, width, estimate(g, cut)
    return stat, result


def decide(g, params, threshold, models):
    fixed = mem.choose(params[0])
    raw = mem.choose(evaluate(g, params))
    choices = np.tile(raw[:, None], (1, 6))
    grid = usable(g)
    unstable = np.zeros(len(g), dtype=bool)
    if grid.any():
        w, average, midpoint = sensitivity(g.loc[grid], params)
        unstable[grid] = w[:, 3].astype(bool)
        choices[unstable, 0] = fixed
        choices[grid, 1] = average
        choices[grid, 3] = np.where(w[:,0] <= threshold, fixed, raw[grid])
        choices[grid, 4] = midpoint
        if models is not None:
            base, full, gap = models
            for j, z, model in ((2, w, full), (5, w[:, :3], gap)):
                regret = base + mem.predict(z, model)[:,0]
                choices[grid, j] = np.where(regret > mem.TOL, fixed, raw[grid])
    return fixed, raw, choices, grid, unstable


def adjust(q, h, model, diagnostic=False):
    stat, result = model
    out = mem.frame(q)
    for k in K:
        out[f'u{k}'] = np.nan
    rows, trace = [], []
    for t, g in q.groupby('ticker'):
        d, (counts, params) = mem.fallback(g, h, t, stat, result, ((0,0,0,0), None))
        out.loc[g.index] = np.repeat(d[:, None], len(out.columns), axis=1)
        valid, x, _ = mem.profile(g)
        raw, grid, unstable = np.empty(0, int), np.empty(0, bool), np.empty(0, bool)
        choices = np.empty((0,6), int)
        if params is not None and valid.any():
            c, p, threshold, models = params
            ix = g.index[valid]
            j, raw, choices, grid, unstable = decide(g.loc[ix], p, threshold, models)
            f = x*c
            out.loc[ix, 'v0'] = f[:,j]
            forecasts = np.take_along_axis(f, choices, axis=1)
            for i, k in enumerate(K):
                out.loc[ix, [k,f'u{k}']] = forecasts[:,[i,i+3]]
                out.loc[ix,f'd{k}'] = f[np.arange(len(f)),raw]
            if diagnostic:
                trace.append((ix, grid, unstable, models is not None))
        for i,k in enumerate(K):
            rows.append(dict(h=h,ticker=t,k=k,n_a=counts[0],n_s=counts[1],
                available=len(raw),grid=int(grid.sum()),unstable=int(unstable.sum()),
                changed=int((choices[:,i]!=raw).sum()),
                other=int((choices[:,i]!=choices[:,i+3]).sum()),n_pre=counts[2],n_post=counts[3]))
    return out, trace if diagnostic else rows


def diagnostics(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year, 1, 1)
    model = fit(data, cut)
    z = data[1]
    for h, g in z[(z.date >= cut) & (z.tp.dt.year == year) & (z.y > 0)].groupby('h'):
        out, trace = adjust(g.drop(columns='y'), h, model, True)
        mask = pd.DataFrame(False, index=g.index, columns=['grid','unstable','active'])
        for ix, grid, unstable, active in trace:
            mask.loc[ix] = np.column_stack((grid,unstable,grid & active))
        price = g.y*(1/out.d5-1/out.v0) + np.log(out.d5/out.v0)
        def contribution(m):
            return price.where(m, 0.).groupby(g.ticker).mean().mean()
        yield dict(branch=branch, h=h, n=len(g), **mask.sum().to_dict(),
                   regret=contribution(mask.unstable),
                   stable_regret=contribution(mask.grid & ~mask.unstable))


if __name__ == '__main__':
    from .round_batch import guard
    from .krug552_554 import preflight
    check = '--check' in sys.argv
    guard(552, check, 553)
    preflight()
    day.early(553, sys.modules[__name__], check)
    early = ROOT/'early_553'
    rows = [r for b in ('full', 'T2019') for r in diagnostics(b)]
    day.save(early/'phase.csv', pd.DataFrame(rows).to_csv(index=False), check)
    prev = pd.read_csv(ROOT/'early_549/validation.csv',float_precision='round_trip')
    got = pd.read_csv(early/'validation.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(prev[['control','v0','diagonal']],
                                  got[['control','v0','diagonal']], check_exact=True)
    yearly = got.loc[got.block.str.len().eq(4) & got.k.eq(5)]
    np.testing.assert_allclose(yearly.diagonal-yearly.model, [v['regret'] for v in rows],
                               rtol=0.,atol=1.e-13)
