"""Pure fixed-M17 ordinary QLIKE diagnostics. No choice or model fitting."""
import numpy as np
from ..deep_840_A1_stable_math.maths import dot
import math


def remainder(b):
    """Numerically accurate expm1(-b)+b; this branch is not a model rule."""
    b=np.asarray(b,float);out=np.empty(b.shape)
    for index in np.ndindex(b.shape):
        value=float(b[index])
        if abs(value)<=.01:
            out[index]=math.fsum((-value)**n/math.factorial(n) for n in range(2,11))
        else: out[index]=math.expm1(-value)+value
    return out


def m17(y):
    y = np.asarray(y, float)
    if y.ndim != 2 or y.shape[1] != 17 or np.isinf(y).any():
        raise ValueError('FIXED_M17_TARGET_SCHEMA')
    ok = np.isfinite(y) & (y > 0)
    n = ok.sum(0)
    if n.min() == 0:
        raise ValueError('M17_EMPTY_NAME_STOP_NO_RENORMALIZATION')
    weights = np.broadcast_to(1./(17*n), y.shape).copy()
    np.testing.assert_allclose(weights[ok].sum(), 1., atol=1.e-14, rtol=0.)
    return ok, weights


def cells(y, candidate, control, weights, ok):
    y, candidate, control, weights, ok = map(np.asarray, (y, candidate, control, weights, ok))
    if any(a.shape != y.shape for a in (candidate, control, weights, ok)) or ok.dtype != bool:
        raise ValueError('CONTRAST_SHAPE')
    if not all(np.isfinite(a[ok]).all() for a in (y, candidate, control, weights)):
        raise ValueError('NONFINITE_CONTRAST')
    if any((a[ok] <= 0).any() for a in (y, candidate, control)) or (weights[ok] <= 0).any():
        raise ValueError('POSITIVE_CONTRAST_REQUIRED')
    b = np.zeros(y.shape); rho = np.zeros(y.shape)
    b[ok] = np.log(candidate[ok]/control[ok]); rho[ok] = y[ok]/control[ok]
    linear = weights*(rho-1)*b
    convex = weights*rho*remainder(b)
    delta = convex-linear
    direct = weights[ok]*(rho[ok]*np.expm1(-b[ok])+b[ok])
    np.testing.assert_allclose(delta[ok], direct, atol=1.e-14, rtol=0.)
    return dict(logratio=b, rho=rho, linear_gain=linear, convex_cost=convex,
                ordinary_delta=delta, gain=-delta)


def profiles(y, candidate, control, weights, ok, groups):
    """Formula from diagnostic833.profile / analysis839; weights never re-normalized."""
    c = cells(y, candidate, control, weights, ok)
    groups = np.broadcast_to(groups, y.shape)
    result = []
    for key in np.unique(groups[ok]):
        take = ok & (groups == key)
        w, r, b = weights[take], c['rho'][take], c['logratio'][take]
        q = y[take]/candidate[take]
        W, A, B = w.sum(), dot(w, q), dot(w, r)
        logratio = np.log1p((A-B)/B)
        relative, scale = W*logratio+dot(w, b), A-B-W*logratio
        ordinary = float(c['ordinary_delta'][take].sum())
        np.testing.assert_allclose(relative+scale, ordinary, atol=1.e-11, rtol=0.)
        result.append(dict(group=str(key), n=int(take.sum()), W=float(W),
            ordinary=ordinary, profile=float(relative), scale=float(scale),
            linear_gain=float(c['linear_gain'][take].sum()),
            convex_cost=float(c['convex_cost'][take].sum())))
    np.testing.assert_allclose(sum(r['ordinary'] for r in result),
                               c['ordinary_delta'].sum(), atol=1.e-11, rtol=0.)
    return result


def concentration(rows):
    """Fixed best1/best5 removal, descriptive, original weights, no refit."""
    if not rows:
        return dict(n=0, total_gain=0., removed=[])
    ordered = sorted(rows, key=lambda r: (r['ordinary'], r['group']))
    total = -sum(r['ordinary'] for r in rows)
    return dict(n=len(rows), total_gain=total, removed=[dict(k=k,
        n_removed=min(k, len(ordered)),
        groups=[r['group'] for r in ordered[:k]],
        remaining_gain=total+sum(r['ordinary'] for r in ordered[:k])) for k in (1, 5)])


def episode_registry(records):
    """One branch/name/actual-target-date event with separate h contributions.

    Never sums different-h gains into an independent-replication statistic.
    Each record has branch/name/target_date/origin/h/gain. Same h may have
    multiple origins; keep them explicitly rather than dropping overlaps.
    """
    events = {}
    for row in records:
        key = (str(row['branch']), str(row['name']), str(row['target_date']))
        if key[2] == 'NaT':
            raise ValueError('ACTUAL_TARGET_DATE_REQUIRED')
        event = events.setdefault(key, dict(branch=key[0], name=key[1], target_date=key[2], by_h={}))
        event['by_h'].setdefault(int(row['h']), []).append(dict(origin=str(row['origin']), gain=float(row['gain'])))
    return [dict(**event, unique_event_count=1, horizons=sorted(event['by_h']))
            for _, event in sorted(events.items())]


def transfer(rows):
    """Fixed branch/h/contrast totals only; no sign selection or pooled p-value."""
    out = {}
    for r in rows:
        key = (r['branch'], int(r['h']), r['contrast'], r['grouping'], r['block'])
        totals = out.setdefault(key, dict(ordinary=0., profile=0., scale=0., linear_gain=0., convex_cost=0.))
        for field in totals:
            totals[field] += r[field]
    return [dict(branch=k[0], h=k[1], contrast=k[2], grouping=k[3], block=k[4], **v)
            for k, v in sorted(out.items())]
