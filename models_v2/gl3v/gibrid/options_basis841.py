"""Frozen841 natural cubic value/derivative and positive roughness geometry."""
import math
import numpy as np


def basis(x, knots, derivative=0):
    x, k = np.asarray(x, float), np.asarray(knots, float)
    if x.ndim != 1 or k.shape != (4,) or not np.isfinite(x).all() or not np.isfinite(k).all():
        raise ValueError('841_BASIS_SCHEMA')
    if not (np.diff(k) > 0).all() or derivative not in (0, 1, 2):
        raise ValueError('841_PRIMARY_KNOTS_OR_DERIVATIVE')
    span = k[-1]-k[0]
    def inside(t, order):
        def d(j):
            left, right = np.maximum(t-k[j], 0.), np.maximum(t-k[-1], 0.)
            if order == 0: return (left**3-right**3)/(k[-1]-k[j])
            if order == 1: return 3*(left**2-right**2)/(k[-1]-k[j])
            return 6*(left-right)/(k[-1]-k[j])
        linear = t if order == 0 else np.ones(len(t)) if order == 1 else np.zeros(len(t))
        return np.column_stack((linear, (d(0)-d(2))/span**2, (d(1)-d(2))/span**2))
    clipped = np.clip(x, k[0], k[-1])
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        out = inside(clipped, derivative)
        for endpoint, mask in ((k[0], x < k[0]), (k[-1], x > k[-1])):
            if not mask.any(): continue
            if derivative == 0:
                value, slope = inside(np.array([endpoint]), 0)[0], inside(np.array([endpoint]), 1)[0]
                out[mask] = value+(x[mask]-endpoint)[:, None]*slope
            elif derivative == 1:
                out[mask] = inside(np.array([endpoint]), 1)[0]
            else:
                out[mask] = 0.
    if not np.isfinite(out).all():
        raise ArithmeticError('841_NONFINITE_BASIS')
    return out


def roughness(knots):
    k = np.asarray(knots, float)
    terms = []
    nodes = np.array([-1/np.sqrt(3), 1/np.sqrt(3)])
    for a, b in zip(k[:-1], k[1:]):
        second = basis((a+b)/2+(b-a)*nodes/2, k, 2)
        terms.extend((second[j], (b-a)/2) for j in range(2))
    out = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            out[i, j] = out[j, i] = math.fsum(w*v[i]*v[j] for v, w in terms)
    return out


def level_block(centered_c, centered_basis):
    if centered_c.shape != (len(centered_basis), 4) or centered_basis.shape[1] != 3:
        raise ValueError('841_LEVEL_BLOCK_SHAPE')
    interaction = np.einsum('ni,nj->nij', centered_c, centered_basis, optimize=False)
    return np.column_stack((centered_basis, interaction.reshape(len(interaction), 12)))
