"""Независимая реализация правил с запаздывающими ответами, SPEC3.md."""

import numpy as np


def _mean(a):
    return a.mean(axis=1, keepdims=True)


def _decompose(a):
    level = -np.log(_mean(np.exp(-a)))
    return a - level, level


def _linear(columns, index, available, ratio, variants):
    """Совместно накапливаем строки [G | B] без регуляризатора."""
    z = np.stack(np.broadcast_arrays(*columns), axis=-1)
    original = z[index]
    weighted = original * ratio[..., None]
    right = (ratio - available)[..., None]
    joined = np.concatenate((weighted, right), axis=-1)
    by_name = original[..., :, None] * joined[..., None, :]
    pooled = by_name.sum(axis=1, keepdims=True)
    identity = np.eye(z.shape[-1])
    bound = np.log(2.0)
    for mode in variants:
        if mode == "FADE":
            totals = pooled.copy()
            for row in range(1, len(totals)):
                totals[row] += (21 / 22) * totals[row - 1]
        elif mode == "DATE":
            weight = np.maximum(1, available.sum(axis=1))
            totals = np.cumsum(pooled / weight[:, None, None, None], axis=0)
        elif mode == "NAME":
            totals = np.cumsum(by_name, axis=0)
        elif mode == "OUT":
            totals = np.cumsum(pooled - by_name, axis=0)
        else:
            totals = np.cumsum(pooled, axis=0)
        gram, rhs = totals[..., :-1], totals[..., -1:]
        beta = np.linalg.solve(gram + identity, rhs)[..., 0]
        yield np.clip((z * beta).sum(-1), -bound, bound)


def _signals(x, a, F):
    def logratio(left, right):
        return np.log(x[left] / x[right])

    experts = "XP C_J D R F835 V837 N838 S839 S840 S841".split()
    g = np.stack([logratio(key, "L_J") for key in experts], axis=-1)
    c, v = g.mean(-1), g.std(-1)
    l = np.log(F)
    k = l - _mean(l)
    d = np.diff(l, axis=0, prepend=l[:1])
    u = x["boundary"]
    m = _mean(a)
    b = a - m
    one = np.ones_like(F)
    yield (a,), (984, 988, 989, 990, 991), ("ALL", "NAME", "OUT", "DATE", "FADE")
    yield (m, b), (985, 986, 987), ("ALL", "DATE", "FADE")
    yield (one,), (994, 995, 996, 997, 998), ("ALL", "DATE", "NAME", "FADE", "OUT")
    yield (one, m, b), (999, 1000, 1001, 1002, 1003), ("ALL", "DATE", "FADE", "NAME", "OUT")
    additions = {
        992: (a * abs(a),),
        993: (m * k, b * k),
        1004: (_mean(d), d - _mean(d)),
        1005: (m * _mean(d), b * (d - _mean(d))),
        1006: (u, u * b),
        1007: (_mean(u), u - _mean(u)),
        1008: (c, v),
        1009: (_mean(c), c - _mean(c), _mean(v), v - _mean(v)),
        1010: (logratio("S841", "K841"), logratio("S839", "K839")),
        1011: (logratio("D", "R"), logratio("C_J", "XP")),
        1012: (logratio("H840", "L_J"), logratio("S840", "L_J")),
        1013: (logratio("F835", "L_J"), logratio("V837", "F835")),
    }
    for key, extra in additions.items():
        yield (m, b, *extra), (key,), ("ALL",)


def _relative_loss(x, index, available, ratio):
    # Обе потери считаются на выпусках даты возникновения прогноза.
    other = x["seen"][available] / x["XP"][index][available]
    base = ratio[available]
    diff = np.zeros_like(ratio)
    diff[available] = (other - 1 - np.log(other)) - (base - 1 - np.log(base))
    return np.cumsum(diff, axis=0), np.cumsum(diff * diff, axis=0)


def _weight(cost):
    return 1 / (1 + np.exp(np.clip(cost, -40, 40)))


def issue(x, s, h, history):
    F = np.asarray(x["L_J"], dtype=np.float64)
    X = np.asarray(x["XP"], dtype=np.float64)
    origin = x["origin"]
    available = origin >= 0
    if not available.any():
        return np.broadcast_to(F, (50,) + F.shape).copy()
    index = np.maximum(origin, 0), np.arange(F.shape[1])
    ratio = np.divide(x["seen"], F[index], where=available, out=np.zeros_like(F))
    a = np.log(X / F)
    corr = {}
    for columns, keys, modes in _signals(x, a, F):
        corr.update(zip(keys, _linear(columns, index, available, ratio, modes)))
    corr[1014], corr[1015] = _decompose(corr[985])
    for key, source in enumerate((987, 988, 1006, 1008, 1003, 1000, 1005, 989), 1016):
        corr[key] = _decompose(corr[source])[0]

    costs, squares = _relative_loss(x, index, available, ratio)
    C, J = _mean(costs), _mean(squares)
    W = _weight(C)
    personal = _weight(costs)
    weights = (W, personal, _weight((17 * C - costs) / 16),
               _weight(C / np.sqrt(1 + J)), _weight(costs / np.sqrt(1 + squares)))
    outputs = [F * np.exp(corr[key]) for key in range(984, 1024)]
    outputs.extend((1 - w) * F + w * X for w in weights)
    profile, level = _decompose(W * a)
    combined = (W * a, profile, _decompose(personal * a)[0] + level,
                corr[1014] + level, profile + _decompose(corr[987])[1])
    outputs.extend(F * np.exp(t) for t in combined)
    result = np.stack(outputs)
    pending = ~np.logical_or.accumulate(available.any(axis=1))
    result[40:, pending] = F[pending]
    return result
