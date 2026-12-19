import numpy as np


def _mean(values):
    return values.mean(axis=1, keepdims=True)


def _center(values):
    return values - _mean(values)


def _diff(values):
    return np.diff(values, axis=0, prepend=values[:1])


def _states(x):
    base = x["L_J"]
    u = np.log(base)
    a = {key: np.log(values / base) for key, values in x.items()}
    experts = np.stack([a[key] for key in
                        ("XP", "C_J", "D", "R", "F835", "V837", "N838",
                         "S839", "S840", "S841")])
    median = np.median(experts, axis=0)
    top = experts.max(axis=0)
    bottom = experts.min(axis=0)
    spread = top - bottom
    du = _diff(u)
    dm = _diff(median)
    s841 = a["S841"] - a["K841"]
    l841 = a["L841"] - a["A841"]
    s840 = a["S840"] - a["K840"]
    s839 = a["S839"] - a["K839"]
    features = [
        median, top + bottom, np.sign(experts).mean(axis=0),
        _center(median), median - np.median(median, axis=1, keepdims=True),
        top + bottom - 2 * median, experts.mean(axis=0) - median,
        (a["XP"] - a["C_J"]) * np.sign(median),
        a["R"] - a["D"], a["T0"] - a["XP"],
        du, _mean(du), _center(du), _diff(du), du * dm,
        _diff(spread), _diff(np.abs(_center(u))),
        _diff(_mean(u)) * _center(u), dm * np.sign(median),
        _diff(_mean(np.abs(_center(u)))),
        s841, l841, s840, s839, a["V838"] - a["K838"],
        s841 * s840, s841 * _center(u), s839 * _center(a["R"]),
        _mean(a["F835"]) * _center(a["D"]), (a["V837"] - a["F835"]) * l841,
    ]
    values = np.stack([np.broadcast_to(z, base.shape) for z in features])
    return (values > 1e-10).astype(np.int8) - (values < -1e-10)


def _factors(hist):
    total = np.zeros((2, 30, 17))
    count = np.zeros((2, 30, 17))
    for previous, _, actual in hist:
        states = _states(previous)
        valid = actual > 0
        ratio = np.where(valid, actual / previous["L_J"], 0)
        for idx, state in enumerate((-1, 1)):
            mask = (states == state) & valid
            total[idx] += (mask * ratio).sum(axis=1)
            count[idx] += mask.sum(axis=1)
    pooled = (170 + total.sum(axis=2, keepdims=True)) / (
        170 + count.sum(axis=2, keepdims=True))
    return (22 * pooled + total) / (22 + count)


def metrics(pred, Y):
    valid = Y > 0
    count = valid.sum(axis=0)
    safe_y = np.where(valid, Y, 1)
    ratio = safe_y / pred
    error = safe_y - pred
    losses = (ratio - np.log(ratio) - 1, error ** 2, np.abs(error))
    means = []
    for idx, loss in enumerate(losses):
        sums = np.where(valid, loss, 0).sum(axis=1)
        per_name = np.divide(sums, count, out=np.full_like(sums, np.nan),
                             where=count > 0)
        if idx == 1:
            per_name = np.sqrt(per_name)
        means.append(np.nanmean(per_name, axis=1))
    return np.stack(means, axis=1)


_EXPERT_KEYS = ("L_J", "XP", "C_J", "D", "R", "F835", "V837", "N838",
                "S839", "S840", "S841")


def _experts(x):
    return np.stack([x[key] for key in _EXPERT_KEYS])


def _weights(loss):
    weights = np.exp(loss.min(axis=0) - loss)
    return weights / weights.sum(axis=0)


def _blend(experts, loss):
    return (_weights(loss)[:, None, :] * experts).sum(axis=0)


def _choose(experts, loss):
    first = (loss <= loss.min(axis=0) + 1e-12).argmax(axis=0)
    return experts[first, :, np.arange(experts.shape[-1])].T


def _ensembles(x, hist):
    experts = _experts(x)
    n_experts, _, names = experts.shape
    totals, ranks, tails, bodies = np.zeros((4, n_experts, names))
    count, tail_count, tail_sum, body_sum = np.zeros((4, names))
    daily_losses, daily_valid, date_parts = [], [], []
    for previous, dates, actual in hist:
        valid = actual > 0
        ratio = np.where(valid, actual / previous["L_J"], 0)
        tail = valid & (ratio > 2)
        body = valid & ~tail
        relative = np.where(valid, actual / _experts(previous), 1)
        loss = relative - np.log(relative) - 1
        totals += loss.sum(axis=1)
        ranks += (((loss[:, None] > loss[None, :]).sum(axis=1) / 10)
                  * valid).sum(axis=1)
        tails += (loss * tail).sum(axis=1)
        bodies += (loss * body).sum(axis=1)
        count += valid.sum(axis=0)
        tail_count += tail.sum(axis=0)
        tail_sum += (ratio * tail).sum(axis=0)
        body_sum += (ratio * body).sum(axis=0)
        daily_losses.append(loss)
        daily_valid.append(valid)
        date_parts.append(dates)
    months = np.concatenate(date_parts).astype("datetime64[M]").astype(int)
    quarters = months // 3
    loss = np.concatenate(daily_losses, axis=1)
    valid = np.concatenate(daily_valid, axis=0)
    regret = np.zeros_like(totals)
    for quarter in np.unique(quarters):
        in_quarter = quarters == quarter
        observations = valid[in_quarter].sum(axis=0)
        quarter_loss = loss[:, in_quarter].sum(axis=1) / np.maximum(observations, 1)
        regret = np.maximum(regret, quarter_loss - quarter_loss.min(axis=0))
    p = (tail_count.sum() + 17) / (count.sum() + 340)
    tail_mean = (tail_sum + 3) / (tail_count + 1)
    body_mean = (body_sum + 17) / (count - tail_count + 19)
    return np.stack([
        _choose(experts, totals),
        _blend(experts, totals),
        1 / (_weights(totals)[:, None, :] / experts).sum(axis=0),
        _blend(experts, totals.mean(axis=1, keepdims=True)),
        _blend(experts, ranks),
        _choose(experts, regret),
        _blend(experts, tails),
        _blend(experts, bodies),
        _blend(experts, (totals.sum(axis=1, keepdims=True) - totals) / 16),
        x["L_J"] * ((1 - p) * body_mean + p * tail_mean),
    ])


def forecast(x, dates, h, hist):
    base = x["L_J"]
    if not hist:
        return np.broadcast_to(base, (40, *base.shape)).copy()
    states = _states(x)
    negative, positive = _factors(hist)
    signed = base * np.where(states < 0, negative[:, None, :],
                             np.where(states > 0, positive[:, None, :], 1))
    return np.concatenate([signed, _ensembles(x, hist)], axis=0)
