"""Pure proposed native weekly-source kernel. No history loader or scorer."""
import sys
import numpy as np
from .queue831 import ess, temperature

RULES = ('N', 'A', 'V', 'M', 'K')


def squared(train, query):
    train, query = np.asarray(train, float), np.asarray(query, float)
    if not np.isfinite(train).all() or not np.isfinite(query).all():
        raise ValueError('unknown inputs must be masked before geometry')
    return np.sum((query[:, None, :] - train[None, :, :]) ** 2, axis=2)


def distances(train_z, query_z, train_c, query_c, train_q, query_q, q0):
    if train_z.shape[1] != 3 or train_c.shape[1] != 3 or train_q.shape[1] != 2:
        raise ValueError('expected three KGE, three calendar and two source columns')
    n = squared(train_z, query_z) / 3.
    a = n + squared(train_c, query_c) / 3.
    v = a + squared(train_q, query_q) / 2.
    constant = np.broadcast_to(np.asarray(q0, float), query_q.shape)
    k = a + squared(train_q, constant) / 2.
    assert (a >= n - 1.e-14).all() and (v >= a - 1.e-14).all()
    return n, a, v, k


def weights(dn, da, dv, dk):
    wn, wa, wv, wk = [np.exp(-d / 2.) for d in (dn, da, dv, dk)]
    wm, t = temperature(da, wv)
    if wm is None:
        return None, t
    result = np.stack((wn, wa, wv, wm, wk))
    np.testing.assert_allclose(wm.sum(), wv.sum(), atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(ess(wm), ess(wv), atol=1.e-8, rtol=0.)
    return result, t


def issue(train_z, query_z, train_c, query_c, train_q, query_q, q0,
          ratio, target_dates, vintage, parent, valid, *, detailed=False):
    """One name/h; common donor bank, source known and masks supplied explicitly."""
    ratio, parent = np.asarray(ratio, float), np.asarray(parent, float)
    valid = np.asarray(valid, bool)
    if len(np.unique(target_dates)) != len(target_dates):
        raise ValueError('personal target dates must be unique')
    if len(ratio) != len(target_dates) or len(ratio) != len(vintage):
        raise ValueError('donor response and clock axes differ')
    if not np.isfinite(ratio).all() or not (ratio > 0).all():
        raise ValueError('native historical responses must be positive finite')
    if not np.isfinite(parent).all() or not (parent > 0).all():
        raise ValueError('query parent must be positive finite')
    out = np.broadcast_to(parent, (5, len(parent))).copy()
    # ESS5, M temperature, V mass, donor count, vintages, q states,
    # ready flag, capped count. Unknown query cells remain uncomputed.
    stats = np.full((len(parent), 12), np.nan)
    stats[:, 10:] = 0.
    detail = dict(mass=np.full(out.shape, np.nan), mu=np.full(out.shape, np.nan),
                  capped=np.zeros(out.shape, bool), weights_known=np.zeros(len(parent), bool))
    def finish():
        return (out, stats, detail) if detailed else (out, stats)
    count, vintages = len(ratio), len(np.unique(vintage))
    levels = len(np.unique(train_q, axis=0))
    stats[:, 7:10] = (count, vintages, levels)
    if count < 22 or vintages < 4 or levels < 3:
        return finish()
    selected = np.flatnonzero(valid)
    if not len(selected):
        return finish()
    ds = distances(train_z, query_z[selected], train_c, query_c[selected],
                   train_q, query_q[selected], q0)
    for row, index in enumerate(selected):
        w, t = weights(*(d[row] for d in ds))
        stats[index, 5] = t
        if w is None:
            continue
        scores = np.array([ess(value, target_dates) for value in w])
        stats[index, :5] = scores
        stats[index, 6] = w[2].sum()
        detail['mass'][:, index] = w.sum(axis=1)
        detail['weights_known'][index] = True
        if min(scores) < 22 - 1.e-10:
            continue
        mu = (22. + w @ ratio) / (22. + w.sum(axis=1))
        shift = np.log(mu)
        detail['mu'][:, index] = mu
        detail['capped'][:, index] = abs(shift) > .5
        out[:, index] = parent[index] * np.exp(np.clip(shift, -.5, .5))
        stats[index, 10:] = (1., int((abs(shift) > .5).sum()))
    assert np.isfinite(out).all() and (out > 0).all()
    assert abs(np.log(out / parent)).max(initial=0.) <= .5 + 1.e-12
    return finish()


def self_test():
    rng = np.random.default_rng(837)
    z, c, q = (rng.normal(scale=.2, size=(80, width)) for width in (3, 3, 2))
    zq, cq, qq = (rng.normal(scale=.2, size=(4, width)) for width in (3, 3, 2))
    dates, vintage = np.arange(80), np.arange(80) // 5
    parent = np.array([1., 2., 3., 4.])
    args = (z, zq, c, cq, q, qq, np.zeros(2), np.ones(80), dates, vintage,
            parent, np.ones(4, bool))
    out, stats = issue(*args)
    np.testing.assert_allclose(out, np.broadcast_to(parent, out.shape), rtol=0., atol=1.e-14)
    assert stats[:, 10].all()
    detailed_out, detailed_stats, detail = issue(*args, detailed=True)
    np.testing.assert_array_equal(out, detailed_out)
    np.testing.assert_array_equal(stats, detailed_stats)
    assert detail['weights_known'].all() and np.isfinite(detail['mass']).all()
    np.testing.assert_allclose(detail['mu'], 1., atol=1.e-14)
    assert not detail['capped'].any()
    # Donor order carries no information; neutral or non-neutral response.
    ratio = rng.lognormal(mean=0., sigma=.2, size=80)
    first, _ = issue(z, zq, c, cq, q, qq, np.zeros(2), ratio, dates,
                     vintage, parent, np.ones(4, bool))
    order = rng.permutation(80)
    second, _ = issue(z[order], zq, c[order], cq, q[order], qq, np.zeros(2),
        ratio[order], dates[order], vintage[order], parent, np.ones(4, bool))
    np.testing.assert_allclose(first, second, atol=1.e-12, rtol=1.e-12)
    try:
        issue(z, zq, c, cq, q, qq, np.zeros(2), ratio, np.zeros(80),
              vintage, parent, np.ones(4, bool))
    except ValueError as error:
        assert 'unique' in str(error)
    else:
        raise AssertionError('duplicate personal v_h accepted')
    # Constant donor q only changes mass: matched A equals V exactly.
    constant = np.full((80, 2), .3)
    dn, da, dv, dk = distances(z, zq, c, cq, constant, qq, np.zeros(2))
    for row in range(4):
        w, _ = weights(dn[row], da[row], dv[row], dk[row])
        np.testing.assert_allclose(w[2], w[3], rtol=1.e-12, atol=1.e-12)
    # Unknown current values are never sent into geometry or logarithms.
    bad_z, bad_c, bad_q = zq.copy(), cq.copy(), qq.copy()
    for value in (bad_z, bad_c, bad_q):
        value[0] = np.nan
    out, stats = issue(z, bad_z, c, bad_c, q, bad_q, np.zeros(2),
        np.full(80, 1.e10), dates, vintage, parent, np.array([0, 1, 1, 1], bool))
    np.testing.assert_array_equal(out[:, 0], np.full(5, parent[0]))
    assert stats[0, 10] == 0 and np.isnan(stats[0, :7]).all()
    np.testing.assert_allclose(out[:, 1:] / parent[1:], np.exp(.5), atol=1.e-14)
    # Structural cold, not a forged positive ESS certificate.
    for count in (0, 6, 21):
        out, stats, detail = issue(z[:count], zq, c[:count], cq, q[:count], qq, np.zeros(2),
            np.ones(count), dates[:count], vintage[:count], parent, np.ones(4, bool), detailed=True)
        np.testing.assert_array_equal(out, np.broadcast_to(parent, out.shape))
        assert not stats[:, 10].any() and np.isnan(stats[:, :7]).all()
        assert np.isnan(detail['mass']).all() and np.isnan(detail['mu']).all()
    # Query clamp K ignores query q while V changes; neither reads Y here.
    first = distances(z, zq, c, cq, q, qq, np.zeros(2))
    second = distances(z, zq, c, cq, q, qq + .4, np.zeros(2))
    np.testing.assert_array_equal(first[3], second[3])
    assert not np.array_equal(first[2], second[2])
    # A ties may make target ESS impossible; common fallback is required.
    matched, _ = temperature(np.zeros(80), np.arange(1., 81.))
    assert matched is None
    print('PASS: pure native kernel neutral/mass/clamp/unknown/cold/cap/ties')


if __name__ == '__main__':
    if '--self-test' not in sys.argv:
        raise SystemExit('pure module: only --self-test; no real history fit permitted')
    self_test()
