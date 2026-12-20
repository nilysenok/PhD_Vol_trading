"""Независимый расчёт по SPEC1.md. Индекс выхода равен номеру минус 884."""

import numpy as np


_BANK = "L_J XP C_J D R F835 V837 N838 S839 S840 S841".split()


def _experts(x):
    return np.stack([x[name] for name in _BANK], axis=-1, dtype=np.float64)


def _mean(z):
    return z.mean(axis=1, keepdims=True)


def _diff(z):
    return np.diff(z, axis=0, prepend=z[:1])


def _shock(z):
    out = np.empty_like(z)
    level = z[0]
    for i, current in enumerate(z):
        out[i] = current - level
        level = (4 * level + current) / 5
    return out


def _designs(x, s, g):
    def ratio(top, bottom):
        return np.log(np.asarray(x[top], dtype=float) / x[bottom])

    l = np.log(np.asarray(x["L_J"], dtype=float))
    a = g[..., 1]
    m = _mean(l)
    b = l - m
    c, v = g.mean(-1), g.std(-1)
    p, n, e = (ratio("S" + key, "K" + key) for key in ("841", "839", "840"))
    dl = _diff(l)
    tl, tm, tc, tv, ta, tp, tn, te = map(_shock, (l, m, c, v, a, p, n, e))
    mc, mv, md, mag = map(_mean, (c, v, dl, abs(dl)))
    dd = dl - md
    days = np.asarray(s, dtype="datetime64[D]").astype(np.int64)[:, None]
    week = 2 * np.pi * ((days + 3) % 7) / 7
    year = 2 * np.pi * days / 365.25
    gap = np.maximum(0, _diff(days) - 1)

    groups = [
        (a, c, v),  # 904
        (_mean(a), a - _mean(a)),
        (dl, _diff(dl)),
        (tl, _shock(dl)),
        (tl, abs(tl)),
        (tc, tv),
        (tm, tl - _mean(tl), tm * b),
        (dl * c, dl * v),
        (a, a * abs(a)),
        (ta, ta * tl),
        (p, n, e),  # 914
        (_mean(p), p - _mean(p), p * b),
        (tp, tn, te),
        (p * n, n * e, p * e),
        (ratio("V837", "F835"), ratio("V838", "K838"), ratio("L841", "A841")),
        (ratio("I839", "K839"), ratio("A838", "K838"), ratio("C840", "K840")),
        (ratio("D", "R"), ratio("C_J", "XP"), ratio("T0", "XP")),
        (mc, mv, c - mc, v - mv),
        (b, b * b, b * mv),
        ((g > 1e-10).mean(-1) - (g < -1e-10).mean(-1), g.max(-1) + g.min(-1) - 2 * c),
        (_diff(m), mag, dd),  # 924
        (dd * md, dd * mag),
        (md - np.median(dl, axis=1, keepdims=True), np.ptp(dl, axis=1, keepdims=True)),
        (_mean(dl > 0) - _mean(dl < 0), md * md),
        (md * a, md * c, md * p),
        (np.sin(week), np.cos(week)),
        (np.sin(year), np.cos(year)),
        (gap, gap * a),
        (dl, dl * mv, dl * (v - mv)),
        tuple(map(_mean, (tl, tc, tp, tn, te))),
    ]
    for columns in groups:
        yield np.stack([np.broadcast_to(z, l.shape) for z in columns], axis=-1)


def _weights(loss):
    raw = np.exp(loss.min(axis=-1, keepdims=True) - loss)
    return raw / raw.sum(axis=-1, keepdims=True)


def _joint(t, r):
    # Отрицательные логиты определены и тогда, когда вес округлился в нуль.
    cost = np.zeros(t.shape[-1])
    if r.size:
        for _ in range(12):
            error = r - 1 / np.einsum("ij,j->i", t, _weights(cost))
            cost += (error[:, None] * t).mean(axis=0)
    return _weights(cost)


def _mixtures(E, quarters, counts, centers, learned):
    F = E[..., 0]
    C = quarters.sum(0)
    A = C.mean(0)
    N = C.shape[0]

    def other(a):
        return (a.sum(0) - a) / (N - 1)

    wp, wg, wo = _weights(C), _weights(A), _weights(other(C))
    recent = quarters[-4:].sum(0)
    adjusted = C * np.divide(counts.mean(), counts, out=np.zeros(N), where=counts > 0)[:, None]
    contrast = quarters - quarters.mean(1, keepdims=True)
    strength = (contrast.mean(0) ** 2).mean(1)
    noise = contrast.var(0).mean(1) / len(quarters)
    share = np.zeros(N)
    if len(quarters) >= 2:
        good = strength > 1e-20
        share[good] = np.maximum(0, 1 - noise[good] / strength[good])
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    np.fill_diagonal(distance, np.inf)
    near = np.argsort(distance, axis=1, kind="stable")[:, :4]
    centered = quarters - quarters[..., :1]

    def mix(w, values=E):
        return (values * w).sum(-1)

    yield mix(other(wp))  # 884
    yield mix(other(wo))
    yield mix(_weights(recent))
    yield mix(_weights(recent.mean(0)))
    yield mix(_weights(adjusted))
    yield mix(_weights(adjusted.mean(0)))
    yield mix(wg + share[:, None] * (wp - wg))
    yield mix(_weights(C[near].mean(1)))
    yield mix(_weights(np.median(C - C[:, :1], axis=0)))
    yield mix(_weights(np.median(centered, axis=1).sum(0)))
    yield np.exp(mix(wg, np.log(E)))  # 894
    yield 1 / mix(wg, 1 / E)
    P = mix(wg)
    yield P * _mean(F / P)
    yield F / _mean(F / P)
    for w in (wp, wo):
        Y = mix(w)
        yield Y * _mean(F / Y)
    scale = _mean(F[..., None] / E)
    profile = mix(wg, E * scale)
    yield profile  # 900
    yield mix(wp, F[..., None] / scale)
    yield profile / mix(wg, scale)
    yield 1 / mix(learned, 1 / E)


def issue(x, s, h, history):
    """История уже отобрана по h. Параметры на блоке выдачи неизменны."""
    current = _experts(x)
    F = current[..., 0]
    if not history:
        return np.broadcast_to(F, (50,) + F.shape).copy()

    losses, features, ratios, inverse = [], [], [], []
    equations = []
    counts = np.zeros(F.shape[1])
    for old, dates, y in history:
        E = _experts(old)
        valid = y > 0
        counts += valid.sum(0)
        q = np.ones_like(E)
        q[valid] = y[valid, None] / E[valid]
        losses.append((q - 1 - np.log(q)).sum(0))
        g = np.log(E / E[..., :1])
        features.append(g)
        inverse.append((E[..., :1] / E)[valid])
        r = y[valid] / E[..., 0][valid]
        ratios.append(r)
        for k, design in enumerate(_designs(old, dates, g)):
            z = design[valid]
            d = z.shape[1]
            if k == len(equations):
                equations.append((17 * np.eye(d), np.zeros(d)))
            matrix, rhs = equations[k]
            matrix += np.einsum("ni,nj->ij", z * r[:, None], z)
            rhs += np.einsum("ni,n->i", z, r - 1)

    learned = _joint(np.concatenate(inverse), np.concatenate(ratios))
    centers = np.concatenate(features).mean(0)
    output = list(_mixtures(current, np.stack(losses), counts, centers, learned))
    for z, (matrix, rhs) in zip(_designs(x, s, np.log(current / F[..., None])), equations):
        beta = np.linalg.solve(matrix, rhs)
        output.append(F * np.exp(np.clip(np.einsum("tni,i->tn", z, beta), -np.log(2), np.log(2))))
    return np.stack(output)
