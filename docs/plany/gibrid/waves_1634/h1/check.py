"""Alternate evaluation of observed contributions and projected bounds, on the same input reader."""
from collections import defaultdict
import csv
from math import exp, fsum, log
from statistics import median, quantiles
import numpy as np
from scipy.optimize import brentq
from .source import blocks, CONTROLS, D, HERE, EPS, run


def table(name, field):
    with (HERE / f'{name}.csv').open() as stream:
        return {(int(row['until']), row['block'], row[field]): row for row in csv.DictReader(stream)}


def verify(row, **values):
    for k, v in values.items():
        assert abs(float(row[k]) - v) < 1e-11, (row, k, v)


def limits(groups, targets, by_name, row, slack):
    # For each group and name store coefficients in A*exp(-b)+B*b+C.
    coefficients = defaultdict(lambda: np.zeros((3, 17)))
    for t, i, ratio, w in targets:
        a, b, c = coefficients[groups[t]]
        a[i] += ratio*w
        b[i] += w
        c[i] -= (1 + log(ratio))*w
    scores = np.zeros(17)
    floor = 0.
    for a, b, c in coefficients.values():
        loss = b.copy()
        ok = b > 0
        loss[ok] += b[ok]*np.log(a[ok]/b[ok]) + c[ok]
        scores += loss
        floor += b.sum()*(1 + log(a.sum()/b.sum())) + c.sum()
    best = np.min([by_name[c] for c in CONTROLS], axis=0)
    assert (abs(best - scores) > 1e-10).all()
    margin = best + slack - scores
    possible = np.flatnonzero(margin > 0)
    width = len(possible)
    for a, b, c in coefficients.values():
        events = []
        current = 0
        for i in possible:
            if b[i] == 0:
                current += 1
                continue
            center = log(a[i]/b[i])
            other = scores[i] - (b[i]*(1+center) + c[i])

            def difference(z):
                return a[i]*exp(-z) + b[i]*z + c[i] + other - best[i] - slack

            lo = brentq(difference, center-100, center, xtol=1e-14)
            hi = brentq(difference, center, center+10000, xtol=1e-14)
            events.extend([(lo, -1), (hi, 1)])
        peak = current
        for _, tag in sorted(events):
            current -= tag
            peak = max(peak, current)
        width = min(width, peak)
    verify(row, floor=floor/17, independent_upper=len(possible))
    return width


def contrast(x, y, v, t, i, w, state, c, row):
    r = y[t, i]/x[c][t, i]
    a = x[c][t, i]/x[D][t, i]
    gain = w * ((1-a)*r + np.log(a))
    sums = defaultdict(float)
    parts = defaultdict(float)
    for j in np.unique(t):
        k = t == j
        mass, u, z = fsum(w[k]), fsum(w[k]*r[k]), fsum(w[k]*r[k]*a[k])
        parts[j] = u-z + mass*log(z/u)
    for dt, g in zip(v[t, i], gain):
        sums[str(dt)] += g
    total, level = fsum(gain), fsum(parts.values())
    assert max(sums, key=sums.get) == row['best_target']
    assert min(sums, key=sums.get) == row['worst_target']
    verify(row, gain=total, level=level, profile=total-level,
           up=fsum(gain[a < 1]), down=fsum(gain[a > 1]),
           low=fsum(gain[r <= 1]), tail=fsum(gain[r > 2]),
           rest5=fsum(sorted(sums.values())[:-5]),
           rest3_names=fsum(sorted(np.bincount(i, weights=gain))[:-3]))
    for j, regime in enumerate(('cold', 'normal', 'high')):
        verify(row, **{regime: fsum(gain[state[t] == j])})


def certificate(targets, by_name):
    # A sign and separation proof for the two active boundaries identified after replay.
    ratio = np.bincount([i for _, i, _, _ in targets],
                        weights=[r*w for _, _, r, w in targets])
    gap = by_name[D] - np.min([by_name[c] for c in CONTROLS], axis=0)
    possible = gap < ratio - 1 - np.log(ratio) - EPS
    above = possible & (ratio > 1)
    below = possible & (ratio < 1)
    assert (above.sum(), below.sum()) == (4, 6)
    first, second = [run.NAMES.index(n) for n in ('RTKM', 'TATN')]
    cut = .94
    at_cut = gap + ratio * (1/cut - 1) + log(cut)
    assert below[first] and below[second] and ratio[second] < cut < ratio[first]
    assert min(at_cut[first], at_cut[second]) > .0003
    print('2018 strict upper <=5', 'mean ratios', ratio[[first, second]],
          'gaps at .94', at_cut[[first, second]])


def main():
    bounds = table('bounds', 'mode')
    gains = table('contrasts', 'control')
    for common, x, s, y, v, _, by_name, *_ in blocks():
        key = common['until'], common['block']
        m = [median(row) for row in np.log(x[D])]
        state = np.array([0 if j < 23 else 1 + int(m[j-1] > quantiles(
            m[j-23:j-1], n=10, method='inclusive')[-1]) for j in range(len(s))])
        t, i = np.nonzero(y > 0)
        personal = 1/np.bincount(i)[i]
        targets = list(zip(t, i, y[t, i]/x[D][t, i], personal))
        if key == (2018, '2018'):
            certificate(targets, by_name)
        for mode, groups in [('block', [0]*len(s)), ('state', state), ('morning', s)]:
            row = bounds.pop((*key, mode))
            loose = limits(groups, targets, by_name, row, 1e-10)
            verify(row, joint_upper=loose)
            strict = limits(groups, targets, by_name, row, -EPS)
            assert strict <= loose
            if strict < loose:
                print('CONTACT', key, mode, 'upper', loose, 'strict', strict)
        for c in CONTROLS:
            if c != D:
                contrast(x, y, v, t, i, personal/17, state, c, gains.pop((*key, c)))
    assert not bounds and not gains
    print('PASS projections=54 contrasts=432')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    main()
