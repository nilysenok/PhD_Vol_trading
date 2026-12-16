"""K839 causal nuisance geometry and native common feature transforms."""
import sys
import numpy as np
from .queue831 import temperature, ess

NUISANCE = ('N', 'A', 'V', 'M', 'K')
FINAL = ('N', 'A', 'V', 'M', 'Q', 'K')
BASE = [0, 1, 2, 3, 4, 5, 9, 10, 11, 12]
SETS = {'N': [0, 1, 2, 3, 4], 'A': BASE,
        'V': BASE + [6], 'M': BASE + [7], 'Q': BASE + [13], 'K': BASE + [8]}
ACTIVE = np.array([[j in SETS[k] for j in range(14)] for k in FINAL])


def first_stage(bank, query, q0):
    n, t = len(bank['s']), len(query['s'])
    H = np.broadcast_to(query['B'], (5, 3, t, 17)).transpose(0, 2, 3, 1).copy()
    mu = np.ones_like(H)
    stats = np.zeros((t, 17, 13))
    stats[:, :, 11] = n
    if n < 22 or len(np.unique(bank['source_level'])) < 3:
        return H, mu, stats
    assert bank['source_known'].all()
    assert np.isfinite(bank['a']).all() and (bank['B'] > 0).all()
    assert np.isfinite(bank['Y']).all() and (bank['Y'] > 0).all()
    known = query['source_known'].astype(bool)
    qc = np.where(known[:, None], query['c'], 0.)
    qv = np.where(known, query['q'], q0)
    dc = ((qc[:, None] - bank['c'][None]) ** 2).sum(2) / 4.
    dv = (qv[:, None] - bank['q'][None]) ** 2
    dk = (q0 - bank['q']) ** 2
    for j in range(17):
        for z in range(3):
            assert len(np.unique(bank['v'][:, j, z])) == n
        ready = query['ready'][:, j] & known
        qa = np.where(ready[:, None], query['a'][:, j], 0.)
        dn = ((qa[:, None] - bank['a'][None, :, j]) ** 2).sum(2)
        distances = [dn, dn + dc, dn + dc + dv, dn + dc + dk[None]]
        rho = bank['Y'][:, j] / bank['B'][:, j, None]
        for k in np.flatnonzero(ready):
            w0, wa, wv, wk = [np.exp(-d[k] / 2.) for d in distances]
            wm, temp = temperature(distances[1][k], wv)
            if wm is None:
                continue
            weights = [w0, wa, wv, wm, wk]
            scores = [ess(w) for w in weights]
            masses = [float(w.sum()) for w in weights]
            valid = min(scores) >= 22.
            stats[k, j, :5] = scores
            stats[k, j, 5:10] = masses
            stats[k, j, 10] = temp
            stats[k, j, 12] = valid
            if not valid:
                continue
            for a, w in enumerate(weights):
                value = (22. + np.einsum('n,nz->z', w, rho, optimize=False)) / (22. + w.sum())
                mu[a, k, j] = value
                H[a, k, j] = query['B'][k, j] * value
    assert np.isfinite(H).all() and (H > 0).all()
    return H, mu, stats


def raw_features(H, parent, c, q):
    """H=(5,n), parent=(n), c=(n,4), q=(n). Unknowns are masked by caller."""
    return np.column_stack([np.log(H[0] / parent), np.log(H[1] / H[0]),
                            np.log(H[2] / H[1]), np.log(H[3] / H[1]),
                            np.log(H[4] / H[1]), c, q])


def normalize(train, current):
    if len(train):
        if not np.isfinite(train).all():
            raise ValueError('unknown H entered ordinary normalizer')
        center = train.mean(0)
        ranges = abs(train - center).max(0)
    else:
        center = ranges = np.zeros(10)
    scale = np.where(ranges > 1.e-10, ranges, 0.)
    def apply(a):
        out = np.zeros_like(a)
        np.divide(a - center, scale, out=out, where=scale > 0)
        return out.clip(-1, 1)
    return apply(train), apply(current), center, scale, ranges


def source_residual(x):
    if len(x) < 22:
        return 0., 0
    a, b = x[:, BASE], x[:, 6]
    beta, _, rank, _ = np.linalg.lstsq(a, b, rcond=1.e-12)
    residual = b - np.einsum('np,p->n', a, beta, optimize=False)
    return float(abs(residual).max(initial=0.)), int(rank)


def self_test():
    from .queue831 import shape
    rng = np.random.default_rng(836)
    n, t = 50, 3
    bank = dict(s=np.arange(n), a=shape(rng.lognormal(size=(n, 17, 22))),
                B=np.ones((n, 17)), Y=np.ones((n, 17, 3)),
                source_known=np.ones(n, bool), source_level=np.arange(n) % 3 + 80.,
                q=np.linspace(-.2, .2, n), c=np.zeros((n, 4)))
    bank['v'] = np.broadcast_to(np.arange(n)[:, None, None], (n, 17, 3))
    query = dict(s=np.arange(t), a=bank['a'][:t], B=np.ones((t, 17)),
                 source_known=np.ones(t, bool), q=np.zeros(t), c=np.zeros((t, 4)),
                 ready=np.ones((t, 17), bool))
    H, mu, stats = first_stage(bank, query, 0.)
    np.testing.assert_allclose(H, 1., atol=1.e-14)
    assert stats[:, :, 12].all()
    np.testing.assert_allclose(stats[:, :, 2], stats[:, :, 3], atol=1.e-8)
    np.testing.assert_allclose(stats[:, :, 7], stats[:, :, 8], atol=1.e-12)
    query['source_known'][0] = False
    unknown, _, flags = first_stage(bank, query, 0.)
    assert not flags[0, :, 12].any()
    np.testing.assert_array_equal(unknown[:, 0], np.ones((5, 17, 3)))
    raw = raw_features(H[:, :, 0, 0], np.ones(t), np.zeros((t, 4)), np.ones(t))
    tr, qu, _, scales, _ = normalize(raw, raw)
    assert (scales == 0).all()
    np.testing.assert_array_equal(tr, 0.)
    np.testing.assert_array_equal(qu, 0.)
    x = np.column_stack([np.ones(50), rng.uniform(-1, 1, (50, 13))])
    assert source_residual(x)[0] > 1.e-10
    x[:, 6] = x[:, 4]
    assert source_residual(x)[0] < 1.e-10
    print('PASS: nuisance multi-h, matched moments, neutral/unknown source, normalization, span')


if __name__ == '__main__' and '--self-test' in sys.argv:
    self_test()
