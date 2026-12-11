"""Independent slow card44 oracles; no production imports or data IO."""
from math import isfinite, log


def positive(values):
    out = list(map(float, values))
    if not all(isfinite(x) and x > 0 for x in out):
        raise ValueError('finite positive prices required')
    return out


def giveback(close, phase, arm_pct, retained_pct):
    """Signal phase, not selected holding. Return bool state after each close."""
    close = positive(close)
    if len(close) != len(phase):
        raise ValueError('shape')
    result = []
    for i, c in enumerate(close):
        if not phase[i]:
            result.append(False)
            continue
        if i == 0 or not phase[i - 1]:
            start = i
            anchor = peak = c
            armed_at = None
            stopped = False
        peak = max(peak, c)
        if armed_at is None and peak / anchor - 1 >= arm_pct / 100:
            armed_at = i
        if (armed_at is not None and i > armed_at and i > start
                and c <= anchor + retained_pct / 100 * (peak - anchor)):
            stopped = True
        result.append(not stopped)
    return result


def tail_concentration(close):
    close = positive(close)
    losses = sorted((max(0., -log(b / a))
                     for a, b in zip(close, close[1:])), reverse=True)
    return sum(losses[:3]) / sum(losses) if sum(losses) else 0.


def previous_tail(close, dates, signal_day, window):
    if len(close) != len(dates) or any(b <= a for a, b in zip(dates, dates[1:])):
        raise ValueError('dates')
    close = positive(close)
    past = [v for v, d in zip(close, dates) if d < signal_day]
    return None if len(past) < window + 1 else tail_concentration(past[-window-1:])


def phase_admission(phase, day, allowed_by_day):
    """Daily condition is inspected once at original phase start."""
    if len(phase) != len(day):
        raise ValueError('shape')
    out = []
    for i, value in enumerate(phase):
        if value and (i == 0 or not phase[i - 1]):
            accepted = bool(allowed_by_day.get(day[i], False))
        out.append(bool(value) and accepted)
    return out


def percentile_mean(*terms):
    """Old ch mathematical definition, rank ties by mid-place."""
    n = len(terms[0])
    if any(len(x) != n for x in terms):
        raise ValueError('shape')
    valid = [j for j in range(n) if all(isfinite(x[j]) for x in terms)]
    out = [float('-inf')] * n
    for j in valid:
        if len(valid) == 1:
            out[j] = .5
        else:
            out[j] = sum((sum(x[k] < x[j] for k in valid)
                          + (sum(x[k] == x[j] for k in valid) - 1) / 2)
                         / (len(valid) - 1) for x in terms) / len(terms)
    return out


def ranked_ids(scores):
    return sorted((j for j, x in enumerate(scores) if isfinite(x)),
                  key=lambda j: (-scores[j], j))


def s50(held, multiplier):
    if len(held) != len(multiplier):
        raise ValueError('shape')
    k = sum(bool(x) for x in held)
    unit = min(.5, 1 / k) if k else 0.
    return [unit * float(m) if h else 0. for h, m in zip(held, multiplier)]


def scalar_execution(close, opened, state, dividend=None, fee=.0005):
    """Own direct sums; independent of bar_series and numpy bincount."""
    close, opened = positive(close), positive(opened)
    if not (len(close) == len(opened) == len(state)):
        raise ValueError('shape')
    dv = [0.] * len(close) if dividend is None else list(dividend)
    p = [0.] + list(state[:-1])
    pp = [0., 0.] + list(state[:-2])
    gc, gn, cost, ent = [], [], [], []
    for i, (c, o) in enumerate(zip(close, opened)):
        gc.append(p[i] * log(c / close[i-1]) if i else 0.)
        gn.append(pp[i] * log(o / close[i-1]) + p[i] * log(c / o) if i else 0.)
        gc[-1] += p[i] * log(1 + dv[i] / c)
        gn[-1] += pp[i] * log(1 + dv[i] / o)
        cost.append(fee * abs(p[i] - (p[i-1] if i else 0.)))
        ent.append(p[i] if i and p[i] > 0 and p[i-1] == 0 else 0.)
    return {'p': p, 'g_close': gc, 'g_next': gn, 'cost': cost, 'entries': ent}
