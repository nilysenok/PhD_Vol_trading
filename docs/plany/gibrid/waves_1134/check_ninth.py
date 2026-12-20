"""Два вложенных одномерных минимума с исключением личных сдвигов."""

import numpy as np


def _step(x, grad, hess, lo, hi, lower):
    """Нуль возрастающей производной остаётся внутри текущего интервала."""
    lo[:] = np.where(grad < 0, x, lo)
    hi[:] = np.where(grad > 0, x, hi)
    proposed = np.clip(x - grad / hess, lower, 1.)
    stop = (abs(proposed - x) <= 2e-15) | (hi - lo <= 2e-15)
    outside = (proposed < lo) | (proposed > hi)
    candidate = np.where(outside, (lo + hi) / 2, proposed)
    return np.where(stop, x, candidate), stop


def _center(v, fitted, count):
    # В 22 условных наблюдениях значение каждого направления равно нулю.
    mean = np.einsum("mit,mit->mi", fitted, v) / count
    return v - mean[:, :, None], mean


def _moment(w, x, y, prior, mx, my):
    observed = np.einsum("mit,mit,mit->m", w, x, y)
    pseudo = np.einsum("mi,mi,mi->m", prior, mx, my)
    return (observed + pseudo) / 17


def _conditional(a, initial, z, u, ratio, mask, count):
    """Ищем b(a). При каждом пробном b заново исключаем 17 сдвигов."""
    lo = np.full_like(a, -1.)
    hi = np.ones_like(a)
    b = initial
    base = ratio * np.exp(-a[:, None, None] * z)
    for _ in range(80):
        w = base * np.exp(-b[:, None, None] * u)
        scale = count / (22 + w.sum(axis=2))
        w *= scale[:, :, None]
        prior = 22 * scale
        du, mu = _center(u, w, count)
        residual = mask - w
        gb = b + np.einsum("mit,mit->m", residual, u) / 17
        hbb = 1 + _moment(w, du, du, prior, mu, mu)
        b, done = _step(b, gb, hbb, lo, hi, -1.)
        if done.all():
            break
    else:
        raise ArithmeticError("conditional root not resolved")

    dz, mz = _center(z, w, count)
    ga = a + np.einsum("mit,mit->m", residual, z) / 17
    haa = 1 + _moment(w, dz, dz, prior, mz, mz)
    hab = _moment(w, dz, du, prior, mz, mu)
    # Производная оптимального b по a обнуляется на жёсткой границе.
    tangent = np.where(abs(b) < 1, -hab / hbb, 0.)
    return b, -np.log(scale), ga, haa + hab * tangent, tangent


def _solve(z, u, ratio, mask):
    count = 22 + mask.sum(axis=1)
    result = np.zeros((len(z), 19))
    rows = np.arange(len(z))
    a = np.zeros(len(rows))
    guess = np.zeros_like(a)
    lo, hi = np.zeros_like(a), np.ones_like(a)
    for _ in range(80):
        b, d, grad, hess, tangent = _conditional(a, guess, z, u, ratio, mask, count)
        new, done = _step(a, grad, hess, lo, hi, 0.)
        result[rows[done]] = np.column_stack((a[done], b[done], d[done]))
        if done.all():
            return result
        guess = np.clip(b + tangent * (new - a), -1, 1)
        keep = ~done
        a, guess, lo, hi = new[keep], guess[keep], lo[keep], hi[keep]
        rows, z, u = rows[keep], z[keep], u[keep]
    raise ArithmeticError("profile root not resolved")


def combine(K, V, U, hist):
    coef = np.zeros((50, 19))
    if hist:
        # Во внутренних массивах последняя ось — даты, перед ней имена.
        base, controls, signals, y = zip(*hist)
        target = np.concatenate(y).T
        valid = target > 0
        if valid.any():
            parent = np.concatenate(base).T
            ratio = np.divide(target, parent, out=np.zeros_like(parent, dtype=float), where=valid)
            z = np.log(np.concatenate(controls, axis=1).transpose(0, 2, 1) / parent)
            u = np.concatenate(signals, axis=1).transpose(0, 2, 1)
            coef = _solve(np.ascontiguousarray(np.tile(z, (2, 1, 1))),
                          np.ascontiguousarray(u, dtype=float), ratio, valid)
    z = np.tile(np.log(V / K), (2, 1, 1))
    correction = (coef[:, 0, None, None] * z + coef[:, 1, None, None] * U
                  + coef[:, None, 2:])
    return K * np.exp(correction), coef
