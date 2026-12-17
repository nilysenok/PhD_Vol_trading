"""Independent artificial-array identities; no project readers/model imports."""
import argparse
import math

import numpy as np
from scipy.optimize import minimize_scalar


def loss(r):
    return r - 1 - np.log(r)


def gain(r, b, w):
    return float(np.sum(w * (r * (-np.expm1(-b)) - b)))


def oracle(r, w, groups):
    answer = 0.0
    b = np.zeros(len(r))
    for key in np.unique(groups):
        use = groups == key
        mass = math.fsum(w[use])
        if mass == 0:
            continue
        total = math.fsum((w * r)[use])
        assert total > 0
        shift = math.log(total / mass)
        answer += total - mass - mass * shift
        b[use] = shift
    return answer, b


def close(a, b):
    assert np.allclose(a, b, rtol=2e-12, atol=2e-13), (a, b)


def main():
    rng = np.random.default_rng(842)
    for _ in range(30):
        r = np.exp(rng.normal(size=35))
        w = rng.uniform(.1, 2, 35)
        w /= w.sum()
        groups = np.arange(35) % 5
        cap, b = oracle(r, w, groups)
        close(cap, gain(r, b, w))
        assert -1e-14 <= cap <= float(w @ loss(r)) + 1e-13
        for key in np.unique(groups):
            use = groups == key
            objective = lambda z: -gain(r[use], z, w[use])
            numerical = minimize_scalar(objective, bounds=(-8, 8), method='bounded',
                                        options={'xatol': 1e-13})
            close(objective(b[use][0]), numerical.fun)
        # Oracle on top of a fixed issued policy uses its residual ratio.
        issued = rng.normal(0, .2, len(r))
        residual, correction = oracle(r * np.exp(-issued), w, groups)
        close(gain(r, issued + correction, w), gain(r, issued, w) + residual)
        cell, _ = oracle(r, w, np.arange(len(r)))
        close(cell, float(w @ loss(r)))
    # Crossed origin/name partitions can spend the same entire reserve twice.
    r = np.full(12, 2.0)
    w = np.full(12, 1 / 12)
    origin, _ = oracle(r, w, np.repeat(np.arange(4), 3))
    name, _ = oracle(r, w, np.tile(np.arange(3), 4))
    perfect = float(w @ loss(r))
    close(origin, perfect)
    close(name, perfect)
    assert origin + name > perfect
    # Zero mass is unavailable, not a division/logarithm of zero.
    close(oracle(np.ones(2), np.zeros(2), np.arange(2))[0], 0)
    close(oracle(np.ones(3), np.ones(3), np.zeros(3))[0], 0)
    # Nonpositive fixed-ray slope rules out improvement only on that ray.
    r = np.array([.4, .8, .7])
    b = np.array([.1, .2, .5])
    w = np.array([.2, .3, .5])
    assert float(w @ (b * (r - 1))) < 0
    assert all(gain(r, t * b, w) <= 1e-15 for t in (0, .1, 1, 8))
    # Finite probability tree: J refines I, independent mean-one label noise.
    muj = np.repeat([1., 3., 2., 6.], 2)
    mui = np.repeat([2., 2., 4., 4.], 2)
    y = muj * np.tile([.6, 1.4], 4)
    risk_i = float(np.mean(loss(y / mui)))
    risk_j = float(np.mean(loss(y / muj)))
    information = float(np.mean(np.log(mui / muj)))
    close(risk_i - risk_j, information)
    close(information, float(np.mean(loss(muj / mui))))
    f0, f1 = mui * 1.2, muj * .9
    excess_i = float(np.mean(loss(mui / f0)))
    excess_j = float(np.mean(loss(muj / f1)))
    close(float(np.mean(loss(y / f0) - loss(y / f1))),
          information + excess_i - excess_j)
    # Compare concrete producer formulas on invented fixed17/missing cells.
    from docs.plany.gibrid.research_strategy_20261217 import budget_math as primary
    mask = np.ones((3, 17), dtype=bool)
    mask[1, 0] = False
    weights = np.broadcast_to(1 / (17 * mask.sum(0)), mask.shape).copy()
    ratio = np.full(mask.shape, 2.)
    ratio[~mask] = np.nan
    shift = np.full(mask.shape, .13)
    shift[~mask] = np.nan
    origins = np.array(['2016-01-04', '2016-02-01', '2016-03-01'], dtype='datetime64[D]')
    packet = dict(original_mask=mask, original_weights=weights,
        origin=origins, names=np.array([f'name{i}' for i in range(17)]),
        actual_target_dates=np.broadcast_to(origins[:, None] + 1, mask.shape),
        context={'key': 'full_2016_1'}, contrasts={label: dict(cells=dict(
            rho=ratio.copy(), logratio=shift.copy())) for label in ('ALJ','LLJ','SLJ','KLJ')})
    summary, detail, carriers = primary.analyze('full_2016_1', packet)
    assert len(summary) == 5 and len(carriers) == int(mask.sum())
    for row in summary:
        effective = ratio[mask] * (1 if row['baseline'] == 'LJ' else np.exp(-.13))
        expected = float(weights[mask] @ loss(effective))
        close(row['overall_oracle_gain'], expected)
        close(row['origin_oracle_gain'], expected)
        close(row['target_date_oracle_gain'], expected)
        close(row['name_oracle_gain'], expected)
        close(row['baseline_loss'], expected)
    print('PASS: independent identities and concrete primary toy/missing-mask; artificial arrays only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.parse_args()
    main()
