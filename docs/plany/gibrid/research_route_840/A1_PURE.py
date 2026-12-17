"""Synthetic finite-reward identities only; no source/model IO or fitted HP."""
import json
import math


def mul(v, m):
    return [sum(v[i] * m[i][j] for i in range(len(v)))
            for j in range(len(v))]


def kernel(hazards, rewards):
    """Two states x two symbolic capped ages, synthetic illustration only."""
    states = [(e, a) for e in range(2) for a in (1, 2)]
    p = [[0.0] * 4 for _ in states]
    r = [[0.0] * 4 for _ in states]
    for i, (e, age) in enumerate(states):
        for en in range(2):
            an = min(age + 1, 2) if en == e else 1
            j = states.index((en, an))
            prob = hazards[e][age - 1] if en != e else 1-hazards[e][age-1]
            p[i][j] = prob
            r[i][j] = prob * rewards[e][en]
    return p, r


def forecast(p0, p, r, h, pi):
    if h < 1 or not 0 <= pi <= 1:
        raise ValueError('HORIZON_OR_BRIDGE_DOMAIN')
    for row in p:
        if any(x < 0 for x in row) or abs(sum(row)-1) > 1e-12:
            raise ValueError('NOT_STOCHASTIC')
    if any(not math.isfinite(x) or x < 0 for row in r for x in row):
        raise ValueError('INVALID_PHYSICAL_REWARD')
    pn = mul(p0, p)
    q = [(1-pi)*a + pi*b for a, b in zip(p0, pn)]
    for _ in range(h-1):
        q = mul(q, p)
    return sum(a*sum(row) for a, row in zip(q, r)), sum(q)


def check():
    p, r = kernel([[.2, .7], [.3, .6]], [[2., 7.], [3., 11.]])
    z = [1., 0., 0., 0.]
    for h in (1, 5, 22):
        lo, mass = forecast(z, p, r, h, 0.)
        hi, _ = forecast(z, p, r, h+1, 0.)
        mid, _ = forecast(z, p, r, h, .4)
        assert abs(mass-1) < 1e-12
        assert abs(mid-(.6*lo+.4*hi)) < 1e-12
        scaled = [[13*x for x in row] for row in r]
        assert abs(forecast(z, p, scaled, h, .4)[0]-13*mid) < 1e-10
        constant = [[9*x for x in row] for row in p]
        assert abs(forecast(z, p, constant, h, .4)[0]-9) < 1e-12
    # Capped tail can exit; zero exit followed by reentry has nonzero mass.
    assert p[1][2] > 0 and p[2][0] > 0
    assert mul(mul(z, p), p)[2] > 0
    # If hazard and reward do not depend on age, initial age cannot matter.
    pm, rm = kernel([[.2, .2], [.3, .3]], [[2., 7.], [3., 11.]])
    for h in (1, 5, 22):
        assert abs(forecast(z, pm, rm, h, .4)[0] -
                   forecast([0., 1., 0., 0.], pm, rm, h, .4)[0]) < 1e-12
    print(json.dumps({'passed': True, 'historical_reads': 0,
                      'fit': False, 'numeric_HP_selected': False,
                      'checks': ['point_reward', 'mass', 'bridge', 'units',
                                 'constant', 'reentry', 'capped_tail',
                                 'age_independence_boundary']}))


if __name__ == '__main__':
    check()
