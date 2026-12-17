"""Pure A/L/S/K issue: inactive common head, active private readiness, cap only here."""
import math
import numpy as np
from .options_objective841 import product


def predict(fitted, parent, z, calendar, level, source_u, common_ready, joint_ready):
    parent, z = np.asarray(parent, float), np.asarray(z, float)
    calendar, level, source_u = map(lambda a:np.asarray(a, float), (calendar, level, source_u))
    common_ready, joint_ready = np.asarray(common_ready), np.asarray(joint_ready)
    if parent.ndim != 2 or parent.shape[1] != 17 or z.shape != parent.shape+(3,):
        raise ValueError('841_QUERY_PARENT_PRIVATE_SCHEMA')
    if common_ready.shape != parent.shape or joint_ready.shape != parent.shape or common_ready.dtype != bool or joint_ready.dtype != bool:
        raise ValueError('841_QUERY_TYPED_READINESS')
    if calendar.shape != (len(parent), 4) or source_u.shape != (len(parent),):
        raise ValueError('841_QUERY_COMMON_SCHEMA')
    if not np.isfinite(parent).all() or (parent <= 0).any():
        raise ValueError('841_QUERY_POSITIVE_NATIVE_PARENT')
    forecasts = np.broadcast_to(parent, (4,)+parent.shape).copy()
    eta = np.zeros_like(forecasts)
    policy = fitted['policy']
    if policy == 'COLD_LJ':
        return dict(forecasts=forecasts, eta=eta, ready=np.zeros_like(common_ready))
    if policy not in ('A_ONLY', 'FULL'):
        raise ValueError('841_QUERY_POLICY')
    active = np.zeros(17, bool); active[fitted['active']] = True
    ready = common_ready.copy()
    ready[:, active] &= joint_ready[:, active]
    rules = ('A',) if policy == 'A_ONLY' else ('A', 'L', 'S')
    for rule in rules:
        parameters = fitted['parameters'][rule]
        private, shared = np.asarray(parameters['private']), np.asarray(parameters['shared'])
        if private.shape != (17, 3) or shared.shape != ({'A':5, 'L':20, 'S':21}[rule],):
            raise ValueError('841_QUERY_COEFFICIENT_SCHEMA')
        if not (np.isfinite(private).all() and np.isfinite(shared).all()) or np.any(private[~active] != 0):
            raise ValueError('841_QUERY_COEFFICIENT_DOMAIN')
    if policy == 'FULL' and level.shape != (len(parent), 15):
        raise ValueError('841_QUERY_FIXED15_LEVEL_COLUMNS')
    for t, i in zip(*np.where(ready)):
        if not np.isfinite(calendar[t]).all() or (active[i] and not np.isfinite(z[t, i]).all()):
            raise ValueError('841_READY_QUERY_UNKNOWN_COORDINATE')
        if policy == 'FULL' and (not np.isfinite(level[t]).all() or not np.isfinite(source_u[t])):
            raise ValueError('841_READY_QUERY_UNKNOWN_SOURCE_FEATURE')
        for rindex, rule in enumerate(rules):
            parameters = fitted['parameters'][rule]
            private, shared = parameters['private'], parameters['shared']
            own = product(z[t, i], private[i]) if active[i] else 0.
            raw = own+float(shared[0])+product(calendar[t], shared[1:5])
            if rule != 'A': raw += product(level[t], shared[5:20])
            if rule == 'S':
                eta[3, t, i] = raw
                forecasts[3, t, i] = parent[t, i]*math.exp(float(np.clip(raw, -.5, .5)))
                raw += float(shared[20])*float(source_u[t])
            eta[rindex, t, i] = raw
            forecasts[rindex, t, i] = parent[t, i]*math.exp(float(np.clip(raw, -.5, .5)))
    if policy == 'A_ONLY':
        forecasts[:] = forecasts[0]; eta[:] = eta[0]
    if not np.isfinite(forecasts).all() or (forecasts <= 0).any() or not np.isfinite(eta).all():
        raise ArithmeticError('841_QUERY_NONFINITE_ISSUED_HEAD')
    return dict(forecasts=forecasts, eta=eta, ready=ready)
