"""Pure finite own-RV reward kernels. No file, calendar-source or model IO."""
import math
import numpy as np

CAP = 11
KAPPA = 22.
GROUPS = np.array([0, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4], dtype=int)
STATES = tuple((e, a) for e in (0, 1) for a in range(1, CAP+1))


def states(values, valid):
    """Keep every canonical key; invalid state resets known-age evidence."""
    values, valid = np.asarray(values, float), np.asarray(valid, bool)
    if values.ndim != 1 or valid.shape != values.shape:
        raise ValueError('STATE_SCHEMA')
    if np.any(valid & (~np.isfinite(values) | (values <= 0))):
        raise ValueError('INVALID_VALID_RV')
    regime = np.full(len(values), -1, int)
    age = np.zeros(len(values), int)
    previous, run = -1, 0
    for k in range(len(values)):
        if k < 22 or not valid[k-22:k+1].all():
            previous, run = -1, 0
            continue
        e = int(values[k] > math.fsum(values[k-22:k])/22.)
        regime[k] = e
        if previous == -1:
            run = 1
        elif previous != e:
            run = 1
            age[k] = 1
        else:
            run += 1
            if age[k-1] > 0:
                age[k] = min(age[k-1]+1, CAP)
        if run >= CAP:
            age[k] = CAP
        previous = e
    return regime, age


def pair_measure(index, next_date):
    index = np.asarray(index, int)
    next_date = np.asarray(next_date)
    if index.ndim != 1 or next_date.shape != index.shape or not len(index):
        raise ValueError('PAIR_SCHEMA')
    if np.any((index < 0) | (index >= 17)):
        raise ValueError('PAIR_NAME')
    if len(set(zip(index.tolist(), next_date.tolist()))) != len(index):
        raise ValueError('DUPLICATE_PAIR_KEY')
    counts = np.bincount(index, minlength=17)
    active = counts >= 22
    if active.sum() < 9 or not active[index].all():
        raise ValueError('PROCESS_COLD_OR_UNFILTERED')
    days = len(np.unique(next_date))
    return days/(17.*counts[index]), counts, days


def fit_kernel(regime, age, next_regime, reward, weights):
    e, a, en = (np.asarray(z, int) for z in (regime, age, next_regime))
    reward, weights = np.asarray(reward, float), np.asarray(weights, float)
    if not (e.shape == a.shape == en.shape == reward.shape == weights.shape):
        raise ValueError('PAIR_SHAPE')
    if e.ndim != 1 or not len(e):
        raise ValueError('EMPTY_PAIR')
    if np.any((e < 0) | (e > 1) | (en < 0) | (en > 1) | (a < 1) | (a > CAP)):
        raise ValueError('PAIR_STATE')
    if not (np.isfinite(reward).all() and (reward > 0).all() and
            np.isfinite(weights).all() and (weights > 0).all()):
        raise ValueError('PAIR_REWARD_WEIGHT')
    count, total = np.zeros((2, 5, 2)), np.zeros((2, 5, 2))
    np.add.at(count, (e, GROUPS[a-1], en), weights)
    with np.errstate(over='raise', invalid='raise'):
        np.add.at(total, (e, GROUPS[a-1], en), weights*reward)
    pooled_n, pooled_t = count.sum(axis=1), total.sum(axis=1)
    pc = (pooled_n+KAPPA/2)/(pooled_n.sum(axis=1, keepdims=True)+KAPPA)
    mc = (pooled_t+KAPPA/2)/(pooled_n+KAPPA/2)
    pa = (count+KAPPA*pc[:, None, :])/(count.sum(axis=2, keepdims=True)+KAPPA)
    prior_cell = KAPPA*pc[:, None, :]
    ma = (total+prior_cell*mc[:, None, :])/(count+prior_cell)
    p, r = np.zeros((3, 22, 22)), np.zeros((3, 22, 22))
    for k, (es, ag) in enumerate(STATES):
        for dest in (0, 1):
            ad = min(ag+1, CAP) if dest == es else 1
            j = dest*CAP+ad-1
            prob = (pc[es, dest], pa[es, GROUPS[ag-1], dest])
            for rule in range(3):
                p[rule, k, j] = prob[int(rule > 0)]
                mu = ma[es, GROUPS[ag-1], dest] if rule == 2 else mc[es, dest]
                r[rule, k, j] = p[rule, k, j]*mu
    if not np.isfinite(r).all() or not (r.sum(axis=2) > 0).all():
        raise ArithmeticError('NONFINITE_REWARD')
    np.testing.assert_allclose(p.sum(axis=2), 1., atol=1e-14, rtol=0.)
    return dict(p=p, r=r, count=count, total=total, pc=pc, mc=mc, pa=pa, ma=ma,
                prior_probability=KAPPA/(count.sum(axis=2)+KAPPA),
                prior_reward=prior_cell/(count+prior_cell),
                pooled_prior_reward=(KAPPA/2)/(pooled_n+KAPPA/2))


def presence(present, weekday):
    present, weekday = np.asarray(present), np.asarray(weekday, int)
    if present.dtype != bool or present.shape != (len(weekday), 17):
        raise ValueError('COMPLETE_KEY_BOOLEAN_MATRIX_REQUIRED')
    if np.any((weekday < 0) | (weekday > 6)):
        raise ValueError('WEEKDAY')
    pi, counts = np.zeros((17, 7)), np.bincount(weekday, minlength=7)
    if counts.min() < 22:
        raise ValueError('PRESENCE_COLD')
    for w in range(7):
        x = present[weekday == w]
        global_p = (x.mean(axis=1).sum()+.5)/(len(x)+1.)
        pi[:, w] = (x.sum(axis=0)+22.*global_p)/(len(x)+22.)
    return pi, counts


def issue(kernel, regime, age, pi, scale):
    if regime not in (0, 1) or age not in range(1, CAP+1):
        raise ValueError('UNKNOWN_QUERY_STATE')
    if not (np.isfinite(pi) and 0 <= pi <= 1 and np.isfinite(scale) and scale > 0):
        raise ValueError('QUERY_SCALE_BRIDGE')
    out = np.empty((3, 3))
    p0 = np.eye(22)[regime*CAP+age-1]
    for rule in range(3):
        p, r = kernel['p'][rule], kernel['r'][rule]
        start = (1-pi)*p0+pi*np.einsum('i,ij->j', p0, p, optimize=False)
        for j, h in enumerate((1, 5, 22)):
            current = start.copy()
            for _ in range(h-1):
                current = np.einsum('i,ij->j', current, p, optimize=False)
            out[rule, j] = scale*np.sum(current*r.sum(axis=1))
    if not (np.isfinite(out).all() and (out > 0).all()):
        raise ArithmeticError('NONFINITE_PHYSICAL_QUOTE')
    return out
