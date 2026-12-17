"""Pure matched native-LJ calibration for A1. No source or artifact readers."""
import numpy as np
from .ordinary839 import solve, moments
from .core839 import helmert

RULES = ('C', 'H', 'S')
WIDTH = {'C': 1, 'H': 2, 'S': 3}


def features(mu, anchor):
    mu, anchor = np.asarray(mu, float), np.asarray(anchor, float)
    if mu.shape != (len(anchor), 3) or anchor.ndim != 1:
        raise ValueError('FEATURE_SHAPE')
    if not (np.isfinite(mu).all() and (mu > 0).all() and
            np.isfinite(anchor).all() and (anchor > 0).all()):
        raise ValueError('KNOWN_PHYSICAL_QUOTES_REQUIRED')
    logs = np.log(mu)
    return np.tanh(np.column_stack((logs[:, 0]-np.log(anchor),
                                    logs[:, 1]-logs[:, 0], logs[:, 2]-logs[:, 1])))


def design(index, origin, x, rule):
    if rule not in RULES:
        raise ValueError('RULE')
    index, origin, x = np.asarray(index, int), np.asarray(origin), np.asarray(x, float)
    if index.ndim != 1 or origin.shape != index.shape or x.shape != (len(index), 3):
        raise ValueError('HEAD_SCHEMA')
    if np.any((index < 0) | (index >= 17)) or not np.isfinite(x).all():
        raise ValueError('HEAD_NAME_OR_FEATURE')
    counts = np.bincount(index, minlength=17)
    active = np.flatnonzero(counts >= 22)
    if len(active) < 9:
        raise ValueError('HEAD_COLD')
    take = np.flatnonzero(np.isin(index, active))
    local = np.searchsorted(active, index[take])
    h = helmert(len(active))
    matrix = np.column_stack((h[local], np.ones(len(take)), x[take, :WIDTH[rule]]))
    days = len(np.unique(origin[take]))
    weights = days/(17.*counts[index[take]])
    penalty = np.r_[np.full(len(active)-1, 22./17.), np.full(1+WIDTH[rule], 22.)]
    return dict(x=matrix, weights=weights, pen=penalty, take=take, ids=active,
                counts=counts, D=days, helmert=h, rule=rule)


def rank_gate(c, h, s):
    for spec in (c, h):
        np.testing.assert_array_equal(spec['take'], s['take'])
        np.testing.assert_array_equal(spec['weights'], s['weights'])
    weighted = [np.sqrt(s['weights'])[:, None]*z['x'] for z in (c, h, s)]
    spectrum = np.linalg.svd(weighted[2], compute_uv=False)
    ref = spectrum[0] if len(spectrum) else 0.
    if not np.isfinite(ref) or ref <= 0:
        raise ArithmeticError('INVALID_ANCHORED_SCALE')
    tau, residuals, ranks, nuisance = 1.e-12*ref, [], [], []
    for small, big in zip(weighted[:2], weighted[1:]):
        u, sig, _ = np.linalg.svd(small, full_matrices=False)
        kept = u[:, sig > tau]
        added = big[:, -1:]
        residual = added-np.einsum('ik,kj->ij', kept,
            np.einsum('ki,kj->ij', kept, added, optimize=False), optimize=False)
        values = np.linalg.svd(residual, compute_uv=False)
        residuals.append(values)
        ranks.append(int((values > tau).sum()))
        nuisance.append(sig)
    return dict(passed=ranks == [1, 1], ranks=np.array(ranks), reference=ref,
                tau=tau, full_spectrum=spectrum, nuisance=nuisance, residuals=residuals)


def unpack(beta, spec):
    beta = np.asarray(beta, float)
    m = len(spec['ids'])
    if beta.shape != (m+WIDTH[spec['rule']],) or not np.isfinite(beta).all():
        raise ValueError('BETA_SCHEMA')
    private = np.zeros(17)
    private[spec['ids']] = np.einsum('ij,j->i', spec['helmert'], beta[:m-1], optimize=False)
    return private, beta[m-1:]


def predict(parameters, anchor, index, x, ready):
    anchor, index = np.asarray(anchor, float), np.asarray(index, int)
    x, ready = np.asarray(x, float), np.asarray(ready, bool)
    if anchor.ndim != 1 or index.shape != anchor.shape or ready.shape != anchor.shape:
        raise ValueError('QUERY_HEAD_SCHEMA')
    if x.shape != (len(anchor), 3) or np.any((index < 0) | (index >= 17)):
        raise ValueError('QUERY_FEATURE_SCHEMA')
    if not (np.isfinite(anchor).all() and (anchor > 0).all()):
        raise ValueError('BASE_ALWAYS_POSITIVE')
    if not np.isfinite(x[ready]).all():
        raise ValueError('READY_WITH_UNKNOWN_FEATURE')
    out = np.broadcast_to(anchor, (4, len(anchor))).copy()
    eta = np.zeros_like(out)
    take = np.flatnonzero(ready)
    for k, rule in enumerate(RULES):
        private, shared = parameters[rule]
        raw = private[index[take]]+shared[0]+np.einsum('ij,j->i', x[take, :WIDTH[rule]], shared[1:], optimize=False)
        if not np.isfinite(raw).all():
            raise ArithmeticError('NONFINITE_HEAD')
        eta[k, take] = raw
        out[k, take] *= np.exp(np.clip(raw, -.5, .5))
        if rule == 'S':
            neutral = private[index[take]]+shared[0]+np.einsum('ij,j->i', x[take, :2], shared[1:3], optimize=False)
            eta[3, take] = neutral
            out[3, take] *= np.exp(np.clip(neutral, -.5, .5))
    if not (np.isfinite(out).all() and (out > 0).all()):
        raise ArithmeticError('NONFINITE_ISSUED_HEAD')
    return out, eta


def policy(active_count, ranks):
    ranks = np.asarray(ranks, int)
    if not 0 <= active_count <= 17 or ranks.shape != (2,) or not np.isin(ranks, (0, 1)).all():
        raise ValueError('HEAD_POLICY_SCHEMA')
    if active_count < 9:
        return 'COLD_LJ'
    return 'FULL' if (ranks == 1).all() else 'C_ONLY'


def predict_with_policy(choice, parameters, anchor, index, x, ready):
    if choice == 'FULL':
        return predict(parameters, anchor, index, x, ready)
    anchor, index, x, ready = map(np.asarray, (anchor, index, x, ready))
    if anchor.ndim != 1 or index.shape != anchor.shape or ready.shape != anchor.shape or x.shape != (len(anchor), 3):
        raise ValueError('QUERY_HEAD_SCHEMA')
    if ready.dtype != bool or np.any((index < 0) | (index >= 17)) or not np.isfinite(x[ready]).all():
        raise ValueError('READY_WITH_UNKNOWN_FEATURE')
    if not (np.isfinite(anchor).all() and (anchor > 0).all()):
        raise ValueError('BASE_ALWAYS_POSITIVE')
    out = np.broadcast_to(anchor, (4, len(anchor))).copy()
    eta = np.zeros_like(out)
    if choice == 'COLD_LJ':
        return out, eta
    if choice != 'C_ONLY':
        raise ValueError('UNKNOWN_HEAD_POLICY')
    private, shared = parameters['C']
    take = np.flatnonzero(ready)
    b = private[index[take]]+shared[0]+np.einsum('ij,j->i', x[take, :1], shared[1:], optimize=False)
    if not np.isfinite(b).all():
        raise ArithmeticError('NONFINITE_C_ONLY')
    eta[:, take] = b
    out[:, take] *= np.exp(np.clip(b, -.5, .5))
    if not (np.isfinite(out).all() and (out > 0).all()):
        raise ArithmeticError('NONFINITE_C_ONLY_QUOTE')
    return out, eta
