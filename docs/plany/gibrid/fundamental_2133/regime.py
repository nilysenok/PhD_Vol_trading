"""Optimistic common regimes. No forecast issue and no optimal dates saved."""
import sys
import numpy as np
import pandas as pd
from . import extend, inputs, release
from .inputs import HERE, bank
from ..waves_1634 import screen


def costs(a, w):
    # C[i,j] is min sum_{i<=t<j} w_t q(a_t/c), minimizer c=sum(w*a)/sum(w).
    def delta(z):
        prefix = np.r_[0., z.cumsum()]
        return prefix[None, :] - prefix[:, None]
    mass = delta(w)
    first = delta(a*w)
    idx = np.triu_indices(len(a)+1, 1)
    res = np.full(mass.shape, np.inf)
    res[idx] = mass[idx]*np.log(first[idx]/mass[idx]) - delta(w*np.log(a))[idx]
    assert res.min() > -1.e-11 and np.max(np.abs(res.diagonal(1))) < 1.e-11
    return np.maximum(res, 0.)


def groups(c, limit, base):
    n = len(c)-1
    assert n >= 3
    best = np.r_[0., np.full(n, np.inf)]
    frontier = []
    first = 0
    for k in range(1, n+1):
        best = (c + best[:, None]).min(axis=0)
        value = base + best[-1]
        assert not frontier or value <= frontier[-1]+1.e-11
        frontier.append(value)
        if not first and value <= limit+1.e-11:
            first = k
        if k >= 3 and first:
            break
    if not first:
        assert abs(frontier[-1]-base) < 1.e-11 and base > limit
    return first, frontier[:3]


def dwell(c, minimum):
    n = len(c)-1
    best = c[0].copy()
    best[0] = 0.
    for j in range(1, n+1):
        stop = j if j == n else j-minimum+1
        if stop > 1:
            best[j] = min(best[j], np.min(best[1:stop] + c[1:stop, j]))
    return best[-1]


def lower(y, p, bench):
    keep = y > 0
    w = keep/(17 * keep.sum(0))
    r = np.where(keep, y/p, 1.)
    mass = w.sum(1)
    good = mass > 0
    w, r, mass = w[good], r[good], mass[good]
    a = (r*w).sum(1)/mass
    b = r/a[:, None]
    base = np.sum(w*(b-1.-np.log(b)))
    idx = a.argsort(kind='stable')
    c = costs(a, mass)
    k, t = groups(c, bench, base)
    m, s = groups(costs(a[idx], mass[idx]), bench, base)
    assert abs(t[0]-s[0]) < 1.e-11
    assert all(x <= y+1.e-11 for x, y in zip(s, t)) and m <= k
    v5, v22 = (base+dwell(c, d) for d in (5,22))
    assert base <= v5+1.e-11 and v5 <= v22+1.e-11 and v22 <= t[1]+1.e-11
    return dict(n=len(a), benchmark=bench, free=base, time1=t[0], time2=t[1], time3=t[2],
                states1=s[0], states2=s[1], states3=s[2], min5=v5, min22=v22, k_time=k, k_states=m)


def run(write):
    for name in ('REGIME_LIMIT.md','regime.py','result/RECEIPT.json','structural_bounds.csv'):
        bank.ref.frozen(HERE/name)
    receipt = bank.read(release.OUT/'RECEIPT.json')
    for name, key in receipt['outputs'].items():
        assert bank.ref.digest(release.OUT/name) == key
    old = pd.read_csv(HERE/'structural_bounds.csv')
    db, data = inputs.build()
    lock = bank.read(release.OUT/'LOCK.json')
    rows = []
    with np.load(release.OUT/'parameters.npz', allow_pickle=False) as reg:
        for key in data:
            branch, block = key.split('_')
            if '2014' in block:
                continue
            b, x, _, _ = data[key][0]
            x = extend.extend(b, x, 1, 0)
            pred = b[..., None]*np.exp(np.einsum('tij,hj->tih', x, reg[key+'_2142']))
            for h in inputs.ANCHORS:
                y, _ = release.truth(key, h, data, db)
                f = pred[:, :, h-1]
                assert release.HASH(f) == lock[key+'_'+str(h)]['forecasts']['2142']
                geo = np.exp(np.log(f).mean(axis=1, keepdims=True))
                ref = old[(old.branch == branch) & (old.block == block) & (old.h == h)]
                for mode, p in [('absolute', f/geo), ('relative', f)]:
                    result = lower(y, p, ref.benchmark.item())
                    assert abs(result['free']-ref.common_min.item()) < 1.e-11
                    rows.append(dict(branch=branch, block=block, h=h, mode=mode, **result))
    assert len(rows) == 108
    df = pd.DataFrame(rows)
    screen.save(HERE/'regime.csv', df, write)
    print(df[~df.block.str.contains('Q')].to_string(index=False))
    q = df[df.block.str.contains('Q')].copy()
    for col in ['time1','time2','time3','states2','states3','min5','min22','free']:
        q[col] = (q[col] <= q.benchmark+1.e-11).astype(int)
    print(q.groupby(['branch','h','mode'])[['time1','time2','time3','states2','states3','min5','min22','free']].sum())


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in ([], ['--write'])
    run(bool(sys.argv[1:]))
