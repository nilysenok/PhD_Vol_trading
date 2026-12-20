"""Независимый расчёт 1184–1233. Сначала минимизируем по b при данном a."""

import numpy as np


_KEYS = "L_J XP C_J R F835 V837 N838 S839 S840 S841".split()


def _directions(x, J, D, U):
    anchor = np.stack([x[name] for name in _KEYS], dtype=np.float64)

    def profile(source):
        return np.log(source / anchor) + np.log((anchor / source).mean(2, keepdims=True))

    first, second = profile(J), profile(D)
    zero = np.zeros_like(first)
    step = np.broadcast_to(np.log(U / J), first.shape)
    peer = np.log(anchor[[1] + [0] * 9] / anchor)
    return (np.tile(anchor, (5, 1, 1)),
            np.concatenate([first, second, first, first, first]),
            np.concatenate([zero, zero, second, step, peer]))


def _dot(x, y):
    return np.einsum("ij,ij->i", x, y) / 17


def _advance(value, gradient, curvature, lo, hi, lower):
    """Защищённый шаг по монотонной производной с сохранением интервала."""
    lo[:] = np.where(gradient < 0, value, lo)
    hi[:] = np.where(gradient > 0, value, hi)
    proposal = np.clip(value - gradient / curvature, lower, 1.)
    outside = (proposal <= lo) | (proposal >= hi)
    bound = ((proposal == lower) & (lo == lower)) | ((proposal == 1) & (hi == 1))
    trial = np.where(outside & ~bound, .5 * (lo + hi), proposal)
    fixed = (abs(proposal - value) < 2e-15) | (hi - lo < 2e-15)
    return np.where(fixed, value, trial), fixed


def _profile(a, guess, z, t, ratio):
    """Значение b(a), производная минимума по a и его локальная кривизна."""
    b = guess.copy()
    lo = np.full_like(b, -1.)
    hi = np.ones_like(b)
    fixed = np.zeros(len(b), dtype=bool)
    expected = np.empty_like(ratio)
    common = a[:, None] * z
    for _ in range(80):
        row = np.flatnonzero(~fixed)
        if not len(row):
            break
        direction = t[row]
        v = ratio[row] * np.exp(-common[row] - b[row, None] * direction)
        gb = b[row] + _dot(1 - v, direction)
        hbb = 1 + _dot(v * direction, direction)
        left, right = lo[row], hi[row]
        b[row], fixed[row] = _advance(b[row], gb, hbb, left, right, -1.)
        lo[row], hi[row] = left, right
        done = fixed[row]
        expected[row[done]] = v[done]
    else:
        raise ArithmeticError("conditional minimization failed")

    ga = a + _dot(1 - expected, z)
    wz = expected * z
    haa = 1 + _dot(wz, z)
    hab = _dot(wz, t)
    hbb = 1 + _dot(expected * t, t)
    # На интервале постоянного граничного b его производная равна нулю.
    db_da = np.where(abs(b) < 1, -hab / hbb, 0)
    return b, ga, haa + hab * db_da, db_da


def _minimize(z, t, ratio):
    a = np.zeros(len(z))
    b = np.zeros_like(a)
    lo, hi = np.zeros_like(a), np.ones_like(a)
    active = np.arange(len(a))
    for _ in range(80):
        old = a[active]
        level, slope, curvature, db = _profile(old, b[active], z, t, ratio)
        left, right = lo[active], hi[active]
        trial, done = _advance(old, slope, curvature, left, right, 0.)
        lo[active], hi[active] = left, right
        a[active] = trial
        b[active] = np.clip(level + db * (trial - old), -1, 1)
        if done.all():
            return np.column_stack((a, b))
        active = active[~done]
        z, t, ratio = z[~done], t[~done], ratio[~done]
    raise ArithmeticError("profile minimization failed")


def combine(x, J, D, U, hist):
    samples = []
    for past, j, d, u, y in hist:
        keep = y > 0
        if keep.any():
            base, z, t = _directions(past, j, d, u)
            samples.append((z[:, keep], t[:, keep], y[keep] / base[:, keep]))
    coef = np.zeros((50, 2))
    if samples:
        data = (np.ascontiguousarray(np.concatenate(parts, axis=1)) for parts in zip(*samples))
        coef = _minimize(*data)
    base, z, t = _directions(x, J, D, U)
    prediction = base * np.exp(coef[:, 0, None, None] * z + coef[:, 1, None, None] * t)
    return prediction, coef
