"""Независимый расчёт переноса по совпадающим целям согласно SPEC4.md."""

import numpy as np


_TERMS = np.array([1, 5, 22])


def _divide(a, b):
    result = np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b)))
    return np.divide(a, b, where=b > 0, out=result)


def _other(a):
    """Сумма по двум другим срокам без вычитания собственного слагаемого."""
    return np.roll(a, 1, axis=0) + np.roll(a, -1, axis=0)


def _contribution(r, m, b):
    # Три независимых элемента симметричной G, затем два элемента B.
    return np.stack((r * m * m, r * m * b, r * b * b, (r - 1) * m, (r - 1) * b), axis=-1)


def _daily(available, r, m, b):
    count = available.sum(0)
    weights = _divide(available, count)
    full = count == 3
    plain = _contribution(r, m, b)

    def combine(values, weight):
        return np.einsum("gtif,gti->tf", values, weight)

    # В последней позиции располагается собственный выпуск O.
    totals = np.empty((11, 3, r.shape[1], 5))
    totals[0] = combine(plain, weights)
    totals[3] = (plain * full[None, :, :, None]).sum(axis=2)
    totals[2] = totals[3].mean(axis=0)
    totals[4] = _other(totals[3]) / 2
    for target, term in enumerate(_TERMS):
        donor = available & (_TERMS[:, None, None] != term)
        totals[1, target] = combine(plain, _divide(donor, donor.sum(0)))
        affinity = 1 / (1 + abs(np.log((_TERMS + 1) / (term + 1))))
        kernel = affinity[:, None, None] * available
        totals[5, target] = combine(plain, _divide(kernel, kernel.sum(0)))

    relative = _divide(r, _divide(r.sum(0), count))
    totals[6] = combine(_contribution(relative, m, b), weights)
    across = _divide(r.sum(2, keepdims=True), available.sum(2, keepdims=True))
    totals[7] = combine(_contribution(_divide(r, across), m, b), weights)
    centered = _contribution(r, m - m.mean(0), b - b.mean(0))
    totals[8] = combine(centered, weights * full)
    others = _divide(_other(r), count - 1)
    totals[9] = combine(_contribution(others, m, b), weights * (count >= 2))
    totals[10] = (plain * available[..., None]).sum(axis=2)
    return totals


def _fit(increments, m, b):
    for t in range(1, increments.shape[2]):
        increments[:, :, t] += increments[:, :, t - 1] * (21 / 22)
    v = increments
    gram = v[..., [0, 1, 1, 2]].reshape(v.shape[:-1] + (2, 2))
    beta = np.linalg.solve(gram + np.eye(2), v[..., 3:, None])[..., 0]

    def predict(coef, x, y):
        return coef[..., :1] * x + coef[..., 1:] * y

    pred = predict(beta, m, b)
    pred[8] = predict(beta[8], m - m.mean(0), b - b.mean(0))
    return np.clip(pred, -np.log(2), np.log(2))


def _level(q):
    return -np.log(np.exp(-q).mean(-1, keepdims=True))


def _profile(q):
    return q - _level(q)


def issue(x):
    F, X = (np.asarray(x[k], dtype=np.float64) for k in ("L_J", "XP"))
    origin = x["origin"]
    available = origin >= 0
    if not available.any():
        return np.broadcast_to(F, (50,) + F.shape).copy()
    a = np.log(X / F)
    m = np.broadcast_to(a.mean(2, keepdims=True), a.shape)
    b = a - m
    index = np.maximum(0, origin)

    def previous(values):
        return np.take_along_axis(values, index, axis=1)

    seen = np.where(available, x["seen"], 0.0)
    r = seen / previous(F)
    increments = _daily(available, r, previous(m), previous(b))
    fitted = _fit(increments, m, b)
    S, O = fitted[:10], fitted[10]
    evidence = np.where(available, r - seen / previous(X) - previous(a), 0.0)
    score = np.cumsum(evidence.sum(2, keepdims=True), axis=1) / F.shape[2]
    W = 1 / (1 + np.exp(-np.clip(score, -40, 40)))
    active = np.logical_or.accumulate(available.any(2, keepdims=True), axis=1)
    P = np.where(active, _profile(W * a), 0.0)

    us, uo = _level(S), _level(O)
    delta = us - uo
    past = np.zeros_like(delta)
    np.cumsum(delta[:, :, :-1] ** 2, axis=2, out=past[:, :, 1:])
    scale = np.sqrt(1 + past)
    profile = S - us
    result = np.concatenate((S, P + us, profile + uo,
                             P + uo + _profile((S - O) / scale),
                             profile + uo + delta / scale))
    np.exp(result, out=result)
    result *= F
    return result
