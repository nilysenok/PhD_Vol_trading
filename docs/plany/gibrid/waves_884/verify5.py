"""Независимый расчёт распределения свидетельств между уровнем и профилем."""

import numpy as np


def _prob(log_odds):
    return 1 / (1 + np.exp(-np.clip(log_odds, -40, 40)))


def _accumulate(daily):
    return _prob(np.cumsum(daily, axis=2))


def _updates(daily):
    """Два вида забывания, по одной рекурсии на каждую пару и срок."""
    faded = np.empty_like(daily)
    shared = np.empty_like(daily)
    evidence = 0.0
    weight = 0.5
    for t in range(daily.shape[2]):
        new = daily[:, :, t]
        evidence = (21 / 22) * evidence + new
        faded[:, :, t] = evidence
        prior = weight + (1 - 2 * weight) / 22
        weight = _prob(np.log(prior / (1 - prior)) + new)
        shared[:, :, t] = weight
    return _prob(faded), shared


def issue(x):
    # Оси рабочих массивов — пара, срок, утро, бумага.
    D = np.stack([x["L_J"]] + [x["A"]] * 4, dtype=np.float64)
    E = np.stack([x[key] for key in ("H840", "H840", "XP", "V838", "B")], dtype=np.float64)
    q = np.log(E / D)
    u = -np.log(np.exp(-q).mean(axis=-1, keepdims=True))
    p = q - u
    valid = (x["origin"] >= 0)[None, ...]
    rows = np.maximum(0, x["origin"])[None, ...]

    def at_issue(values):
        return np.take_along_axis(np.broadcast_to(values, D.shape), rows, axis=2)

    r = np.where(valid, x["seen"][None, ...], 0.0) / at_issue(D)

    def gain(shift, ratio):
        # expm1 сохраняет малые изменения при близких прогнозах.
        return np.where(valid, -shift - ratio * np.expm1(-shift), 0.0)

    old_q = at_issue(q)
    c = gain(old_q, r)
    s = gain(at_issue(u), r)
    b = gain(at_issue(p), r)
    f = (s + c - b) / 2
    g = (b + c - s) / 2

    def pooled(v):
        count = np.maximum(1, valid.sum(axis=1, keepdims=True))
        cross = v.sum(axis=1, keepdims=True) / count
        return _accumulate(cross.mean(axis=-1, keepdims=True))

    def global_weight(v):
        return _accumulate(v.mean(axis=-1, keepdims=True))

    count = valid.sum(axis=-1, keepdims=True)
    mean_r = r.sum(axis=-1, keepdims=True) / np.maximum(1, count)
    relative = np.divide(r, mean_r, out=np.zeros_like(r), where=mean_r > 0)
    daily = c.mean(axis=-1, keepdims=True)
    faded, shared = _updates(daily)
    wf, wg = global_weight(f), global_weight(g)
    result = np.empty((len(D), 10, *D.shape[1:]))
    for k, weight in enumerate((_accumulate(daily), faded, shared,
                                _accumulate(c.sum(axis=-1, keepdims=True)))):
        result[:, k] = weight * q
    result[:, 4] = global_weight(s) * u + global_weight(b) * p
    result[:, 5] = wf * u + wg * p
    result[:, 6] = wf * u + _accumulate(g) * p
    result[:, 7] = pooled(f) * u + pooled(g) * p
    result[:, 8] = global_weight(gain(old_q, relative)) * q
    result[:, 9] = _accumulate(f.sum(axis=-1, keepdims=True)) * u + wg * p
    np.exp(result, out=result)
    result *= D[:, None]
    return result.reshape(50, *D.shape[1:])
