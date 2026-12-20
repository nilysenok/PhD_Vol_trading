"""Независимая реализация правил 934–983 по SPEC2.md."""

import numpy as np


def _market(value, ready):
    count = ready.sum(1, keepdims=True)
    total = np.where(ready, value, 0.0).sum(1, keepdims=True)
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def _groups(x, selected):
    ready = x["z15"] == 1

    def logratio(num, den):
        result = np.zeros(ready.shape)
        result[ready] = np.log(x[num][ready] / x[den][ready])
        return result

    def field(name):
        return np.where(ready, np.asarray(x[name], dtype=float), 0.0)

    def market(z):
        return np.broadcast_to(_market(z, ready), ready.shape)

    def split(t, v):
        mt, mv = market(t), market(v)
        return mt, t - mt, mv, v - mv

    B, C, P, S, K, Q, V, A, T, U, D1, D2, O, Z = (field(f"z{i}") for i in range(1, 15))
    S = S - 0.5
    L = (B, C, P, S)
    G = (*L, O)
    R = (*G, T, U)
    age, pre = field("age"), field("pre")
    a = logratio("XP", "L_J")
    m = market(a)
    b = a - m
    w = logratio("r5", "r22")
    j = logratio("z0", "r5")
    u = logratio("r22", "L_J")
    lag = logratio("z0", "lag")
    e = j - pre
    mj, dj, mw, dw = split(j, w)
    full = (m, b, j, w, u, T, U, O)
    groups = [
        (B,),  # 934
        (C, P),
        L,
        G,
        R,
        (*G, D1, D2),
        (*L, T, U),
        (*G, Z),
        (*R, T * j, U * j),
        (*R, T * S, U * S),
        (K, Q),  # 944
        (Q, C, Q * C),
        (V, A),
        (S, V, S * V),
        (K, S, K * S),
        (B, S, B * S),
        (A, T, A * T),
        (Q, O, Q * O),
        (B, K, Q, V, A),
        (*R, K, Q, V, A),
        (j, w, u),  # 954
        (j, w, u, pre),
        (j, w, u, e * A),
        (lag, pre, lag * pre),
        (j, abs(j), w, abs(w)),
        (j, w, u, j * Q, w * Q),
        (j, w, u, j * B, w * B),
        (j, w, u, j * S, w * S),
        (j, w, u, j * T, w * T, j * U, w * U),
        (j, w, u, O, T, U),
        (mj, dj, mw, dw),  # 964
        split(B, S),
        split(T, U),
        split(O, Q),
        split(V, A),
        (mj, dj, mj * (S - market(S)), mj * (T - market(T))),
        (market(V) * V, market(S) * S, market(B) * B),
        (mj, market(abs(j)), mw, market(Q), market(B)),
        (age, C, age * B, age * V),
        (m, b, m * mj, b * dj),
        (m, b),  # 977
        (a, T, U, O),  # 978
        full,  # 982
    ]
    for columns in groups:
        yield np.column_stack([column[selected] for column in columns])


# Повторно используем одинаковые поправки для выделения профиля и уровня.
_FITS = [*range(934, 974), 977, 978, 982]
_PROFILE = {974: 938, 976: 954, 977: 977, 978: 978, 979: 964, 980: 952, 981: 982}
_LEVEL = {975: 938, 983: 982}


def issue(x, s, h, history):
    F = np.asarray(x["L_J"], dtype=float)
    result = np.broadcast_to(F, (50,) + F.shape).copy()
    if not history:
        return result
    ready = x["z15"] == 1
    if not np.any(ready):
        return result

    # Блок хранит сумму квадратов, взвешенную матрицу Грама и правую часть.
    moments = {}
    count = 0
    for old, _, y in history:
        sample = (old["z15"] == 1) & (y > 0)
        if not np.any(sample):
            continue
        r = y[sample] / old["L_J"][sample]
        count += len(r)
        for key, z in zip(_FITS, _groups(old, sample)):
            if key not in moments:
                d = z.shape[1]
                moments[key] = (np.zeros(d), np.zeros((d, d)), np.zeros(d))
            squares, gram, rhs = moments[key]
            squares += (z * z).sum(0)
            gram += np.einsum("ni,nj->ij", z * r[:, None], z)
            rhs += np.einsum("ni,n->i", z, r - 1)
    if not count:
        return result

    predictions = {}
    bound = np.log(2)
    for key, z in zip(_FITS, _groups(x, ready)):
        squares, gram, rhs = moments[key]
        scale = np.sqrt(squares / count + 1e-6)
        normalized = gram / np.outer(scale, scale)
        beta = np.linalg.solve(normalized + 170 * np.eye(len(scale)), rhs / scale)
        c = np.einsum("ni,i->n", z / scale, beta)
        predictions[key] = np.clip(c, -bound, bound)

    for number, row in enumerate(result, start=934):
        key = _PROFILE.get(number, _LEVEL.get(number, number))
        c = predictions[key]
        if number in _PROFILE or number in _LEVEL:
            inverse = np.zeros(F.shape)
            inverse[ready] = np.exp(-c)
            norm = np.broadcast_to(_market(inverse, ready), F.shape)[ready]
            if number in _LEVEL:
                row[ready] /= norm
                continue
            row[ready] *= np.exp(c) * norm
        else:
            row[ready] *= np.exp(c)
    return result
