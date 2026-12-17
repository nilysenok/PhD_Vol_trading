"""Pure dated canonical-key process fitting and strictly past query projection."""
import numpy as np
from . import a1_kernel840 as k

START = np.datetime64('2014-01-01', 'D')
DEFECT = np.datetime64('2015-01-20', 'D')


def history(name, dates, values):
    dates, values = np.asarray(dates, dtype='datetime64[D]'), np.asarray(values, float)
    if dates.ndim != 1 or values.shape != dates.shape or np.isnat(dates).any():
        raise ValueError('HISTORY_SCHEMA')
    if (dates < START).any() or (dates[1:] <= dates[:-1]).any():
        raise ValueError('HISTORY_KEY_ORDER')
    valid = np.isfinite(values) & (values > 0)
    if name == 'IRAO':
        valid &= dates != DEFECT
    regime, age = k.states(values, valid)
    return dates, values, valid, regime, age


def fit(names, dates, values, cut):
    """Caller has separately proved complete AS_STORED key-domain/source grant."""
    cut = np.datetime64(cut, 'D')
    if len(names) != 17 or len(set(names)) != 17 or len(dates) != 17 or len(values) != 17:
        raise ValueError('FIXED17_HISTORY')
    if cut <= START or np.isnat(cut):
        raise ValueError('CUT')
    civil = np.arange(START, cut, dtype='datetime64[D]')
    weekdays = (civil.astype(np.int64)+3) % 7
    present = np.zeros((len(civil), 17), bool)
    counts, ell = np.zeros(17, int), np.full(17, np.nan)
    blocks, state_cold = [], np.zeros(17, int)
    for i, name in enumerate(names):
        d, q, good, e, a = history(name, dates[i], values[i])
        if (d >= cut).any():
            raise ValueError('FIT_FUTURE_OR_CURRENT_KEY')
        present[(d-START).astype(int), i] = True
        if len(q) >= 22 and good[-22:].all():
            ell[i] = np.mean(q[-22:])
        take = (a[:-1] > 0) & (a[1:] > 0) & good[1:]
        state_cold[i] = int(len(q)-np.count_nonzero(a))
        use = np.flatnonzero(take) if np.isfinite(ell[i]) and ell[i] > 0 else np.empty(0, int)
        counts[i] = len(use)
        blocks.append((d, q, e, a, use))
    active = counts >= 22
    result = dict(cut=cut, names=np.array(names), counts=counts, active=active,
                  ell=ell, state_cold=state_cold, ready=False, source_start=START)
    try:
        pi, civil_counts = k.presence(present, weekdays)
    except ValueError as exc:
        if str(exc) != 'PRESENCE_COLD':
            raise
        result['cold_reason'] = 'PRESENCE_COLD'
        return result
    result.update(pi=pi, civil_counts=civil_counts)
    if active.sum() < 9:
        result['cold_reason'] = 'PROCESS_COLD'
        return result
    idx, ds, es, ages, ens, ys = [], [], [], [], [], []
    for i in np.flatnonzero(active):
        d, q, e, a, use = blocks[i]
        idx.extend(np.full(len(use), i)); ds.extend(d[use+1])
        es.extend(e[use]); ages.extend(a[use]); ens.extend(e[use+1])
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            ys.extend(q[use+1]/ell[i])
    idx, ds = np.asarray(idx, int), np.asarray(ds, dtype='datetime64[D]')
    weights, filtered_counts, days = k.pair_measure(idx, ds)
    model = k.fit_kernel(es, ages, ens, ys, weights)
    result.update(ready=True, kernel=model, pair_i=idx, pair_next_date=ds,
                  pair_e=np.asarray(es), pair_age=np.asarray(ages), pair_en=np.asarray(ens),
                  pair_reward=np.asarray(ys), pair_weight=weights, pair_D=days,
                  filtered_counts=filtered_counts)
    return result


def query(model, dates, values, axis):
    """Actual source arrivals are sliced BEFORE calling history/state helpers."""
    axis = np.asarray(axis, dtype='datetime64[D]')
    if axis.ndim != 1 or np.isnat(axis).any() or (axis < model['cut']).any():
        raise ValueError('QUERY_AXIS')
    if (axis[1:] <= axis[:-1]).any():
        raise ValueError('QUERY_ORDER')
    mu = np.full((len(axis), 17, 3, 3), np.nan)
    reason = np.full((len(axis), 17), 1, int)
    last_date = np.full((len(axis), 17), np.datetime64('NaT', 'D'))
    state = np.full((len(axis), 17, 2), -1, int)
    if not model['ready']:
        return dict(mu=mu, reason=reason, last_date=last_date, state=state)
    for i, name in enumerate(model['names']):
        if not model['active'][i]:
            reason[:, i] = 2
            continue
        d, q = np.asarray(dates[i], dtype='datetime64[D]'), np.asarray(values[i], float)
        for t, s in enumerate(axis):
            stop = d.searchsorted(s, side='left')
            past_d, _, _, e, a = history(name, d[:stop], q[:stop])
            if not len(past_d) or a[-1] == 0:
                reason[t, i] = 3
                continue
            last_date[t, i], state[t, i] = past_d[-1], [e[-1], a[-1]]
            weekday = int((s.astype(np.int64)+3) % 7)
            mu[t, i] = k.issue(model['kernel'], e[-1], a[-1], model['pi'][i, weekday], model['ell'][i])
            reason[t, i] = 0
    return dict(mu=mu, reason=reason, last_date=last_date, state=state)
