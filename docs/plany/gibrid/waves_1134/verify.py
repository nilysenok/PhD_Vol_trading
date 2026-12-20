"""Независимый расчёт выпуска по CORE.md. Все транспозиции без сопряжения."""

import numpy as np


def _arrival(pi, weekdays):
    """Распределение дня первого, пятого и двадцать второго успеха."""
    chance = np.asarray(pi, dtype=np.float64)
    mass = np.zeros((len(weekdays), 17, 22))
    mass[:, :, 0] = 1
    weights = np.empty((len(weekdays), 17, 3, 150))
    for day in range(1, 151):
        p = chance[:, (weekdays + day) % 7].T[:, :, None]
        weights[..., day - 1] = p * mass[..., [0, 4, 21]]
        new = mass * (1 - p)
        new[..., 1:] += mass[..., :-1] * p
        mass = new
    # Остаток считаем напрямую, поскольку 1 минус сумму масс теряет точность.
    if np.any(mass.sum(-1) > 1e-20):
        raise ValueError("unresolved probability after 150 days")
    return weights


def _params(theta, loc):
    batch = theta.shape[0]
    alpha = theta[:, :17] + loc
    load = theta[:, 17:34]
    phi = np.tanh(theta[:, 34:52])
    var = np.ones_like(phi)
    var[:, 1:] = np.exp(theta[:, 52:69]) / (1 - phi[:, 1:] ** 2)
    L = np.zeros((batch, 17, 17), dtype=theta.dtype)
    row, col = np.tril_indices(17)
    L[:, row, col] = theta[:, 69:]
    i = np.arange(17)
    L[:, i, i] = np.exp(L[:, i, i])
    R = np.einsum("bik,bjk->bij", L, L)
    return alpha, load, phi, var, R


def _filter(rv, offsets, alpha, load, phi, var, R):
    """Достаточные для выпуска координаты состояния на начало указанных дат."""
    batch = len(phi)
    mean = np.zeros_like(phi)
    cov = np.zeros((batch, 18, 18), dtype=phi.dtype)
    ix = np.arange(18)
    cov[:, ix, ix] = var
    scale = phi[:, :, None] * phi[:, None, :]
    innovation = var * (1 - phi ** 2)
    baseline = alpha - R.diagonal(axis1=1, axis2=2) / 2
    coef = np.empty((batch, len(offsets), 17, 5), dtype=phi.dtype)
    next_row = 0
    for t in range(int(offsets[-1]) + 1):
        if t == offsets[next_row]:
            fields = coef[:, next_row]
            fields[..., 0] = mean[:, :1] * load
            fields[..., 1] = mean[:, 1:]
            fields[..., 2] = .5 * (cov[:, :1, 0] - 1) * load ** 2
            fields[..., 3] = .5 * (cov.diagonal(axis1=1, axis2=2)[:, 1:] - var[:, 1:])
            fields[..., 4] = cov[:, 0, 1:] * load
            next_row += 1
            if next_row == len(offsets):
                break

        mean *= phi
        cov *= scale
        cov[:, ix, ix] += innovation
        ids = np.flatnonzero(rv[t] > 0)
        if not len(ids):
            continue
        state = ids + 1
        w = load[:, ids]
        # Из-за структуры H для одной бумаги нужны только общий и личный факторы.
        cross = cov[:, :, state] + cov[:, :, :1] * w[:, None, :]
        obs = cross[:, state, :] + w[:, :, None] * cross[:, :1, :]
        obs += R[:, ids[:, None], ids]
        error = np.log(rv[t, ids]) - baseline[:, ids] - mean[:, state] - w * mean[:, :1]
        gain_t = np.linalg.solve(obs, cross.swapaxes(1, 2))
        mean += np.einsum("bji,bj->bi", gain_t, error)
        cov -= np.einsum("bij,bjk->bik", cross, gain_t)
        cov = .5 * (cov + cov.swapaxes(1, 2))
    return coef


def _project(coef, alpha, load, phi, var, calendar, groups):
    # Из стационарной дисперсии выносим часть, не зависящую от дня погашения.
    base = alpha + .5 * (load ** 2 + var[:, 1:])
    powers = np.cumprod(np.broadcast_to(phi[..., None], (*phi.shape, 151)), axis=2)
    common = np.broadcast_to(powers[:, :1, 1:], powers[:, 1:, 1:].shape)
    local = powers[:, 1:, 1:]
    basis = np.stack((common, local, common ** 2, local ** 2, common * local), axis=2)
    result = np.empty((*coef.shape[:3], 3), dtype=coef.dtype)
    for k, weights in enumerate(calendar):
        rows = np.flatnonzero(groups == k)
        path = np.einsum("btij,bijd->btid", coef[:, rows], basis)
        path += base[:, None, :, None]
        np.exp(path, out=path)
        result[:, rows] = np.einsum("btid,ihd->btih", path, weights)
    return result


def predict(theta, loc, pi, rv, start, dates):
    """Прогноз до наблюдений дня выпуска, в том числе для утра за концом rv."""
    dtype = np.complex128 if np.iscomplexobj(theta) else np.float64
    theta = np.asarray(theta, dtype=dtype)
    days = np.asarray(dates, dtype=np.int64)
    if not len(days):
        return np.empty((len(theta), 0, 17, 3), dtype=dtype)
    weekdays, groups = np.unique((days + 3) % 7, return_inverse=True)
    calendar = _arrival(pi, weekdays)
    params = _params(theta, loc)
    coef = _filter(np.asarray(rv, dtype=np.float64), days - start, *params)
    return _project(coef, *params[:4], calendar, groups)
