"""Разложение движения уже определённых позиций AY06 по двум меткам M10.

Фиксированы исходные покупки и продажи на закрытии. F и E — первые два
наблюдаемых открытия одной следующей собственной основной сессии. Метки
делят доход, дополнительных исполнений, комиссий или отборов нет.
"""

from math import fsum, isfinite, log, log1p

import numpy as np

if __package__:
    from .ay_independent import ay06
else:
    from ay_independent import ay06


def _bars(frame):
    return tuple(np.asarray(frame[field]) for field in ("datetime", "high", "low", "close"))


def _openings(frame):
    stamps = np.asarray(frame["datetime"], dtype="datetime64[ns]")
    dates = stamps.astype("datetime64[D]")
    minutes = (stamps - dates).astype("timedelta64[m]").astype(int)
    use = (minutes >= 590) & (minutes < 1140)
    if not np.array_equal(use, np.asarray(frame["sessiya"]) == "osnovnaya"):
        raise ValueError("inconsistent main session")
    order = np.argsort(stamps)
    take = order[use[order]]
    return dates[take], minutes[take], np.asarray(frame["open"])[take]


def _dividends(a, events):
    # Только переходы между собственными датами внутри среза. Проводку
    # в день покупки получает прежняя позиция, если она была.
    amount = np.zeros(len(a["days"]))
    for day, value in events:
        j = a["days"].searchsorted(np.datetime64(day, "D"), side="right")
        if 0 < j < len(amount):
            amount[j] += float(value)
    benefit = np.zeros_like(amount)
    for j in np.flatnonzero(amount):
        benefit[j] = log1p(amount[j] / a["raw"][j - 1])
    return benefit


def _lag(a, i):
    index = int(a["index_last"][i])
    return None if index < 0 else index - int(a["last"][i])


def _split(row, a, i, j, openings):
    dates, minutes, prices = openings
    day = a["days"][i + 1]
    start = dates.searchsorted(day)
    length = dates.searchsorted(day, side="right") - start
    if length != a["count"][i + 1] or minutes[start] != a["first"][i + 1]:
        raise ValueError("next session mismatch")
    row["next"] = str(day)
    for offset, tag in enumerate(("f", "e")):
        if offset >= length:
            break
        point = float(prices[start + offset])
        if not isfinite(point) or point <= 0:
            raise ValueError("invalid opening price")
        row[tag] = int(minutes[start + offset])
        before = log(point / a["raw"][i]) + row["div_first"]
        after = log(a["raw"][j] / point) + row["div_after"]
        if abs(before + after - row["gross"]) > 1e-12:
            raise ValueError("split gross mismatch")
        row["pre_" + tag] = before
        row["post_" + tag] = after


def split_ay(ticker, frame, index_frame, events):
    """По одной записи на каждую покупку в срезе. events относятся к одной бумаге.

    buy, next, sell — даты ISO, f и e — минуты МСК начала соответствующего
    бара. buy_lag и sell_lag — разность последних меток индекса и акции
    на датах исполнения. При недостающей метке или дате ставится None.
    nights — число переходов между наблюдаемыми днями бумаги. При продаже
    на закрытии cross означает пересечение, due — пятый переход, возможны оба.

    Доли до усреднения по бумагам и веса сборки. pre_f и pre_e включают
    div_first на первом переходе, post_f и post_e содержат div_after.
    Любая пара даёт gross. Исходная комиссия fee вычитается один раз в net.
    При sell=None движение заканчивается последним собственным закрытием
    в срезе, снимается только комиссия покупки. Вошедшая из прогрева
    позиция без покупки в срезе отдельной записи не создаёт.
    """
    events = tuple(events)
    a = ay06(ticker, _bars(frame), _bars(index_frame), events)
    buys = np.flatnonzero(a["buy"])
    if not buys.size:
        return []
    sales = np.flatnonzero(a["sell"])
    openings = _openings(frame)
    div = _dividends(a, events)
    result = []
    for i in buys:
        # Продажа в день повторной покупки относится к предыдущему владению.
        k = sales.searchsorted(i, side="right")
        closed = bool(k < len(sales))
        j = int(sales[k]) if closed else len(a["days"]) - 1
        nights = int(j - i)
        cross = bool(closed and a["cross"][j])
        due = closed and nights == 5
        if nights > 5 or closed != (cross or due) or (not closed and nights >= 5):
            raise ValueError("inconsistent AY06 exit")
        gross = fsum(a["gro"][i + 1:j + 1])
        fee = 0.001 if closed else 0.0005
        row = dict(ticker=ticker, buy=str(a["days"][i]), next=None,
                   sell=str(a["days"][j]) if closed else None, nights=nights,
                   buy_lag=_lag(a, i), sell_lag=_lag(a, j) if closed else None,
                   cross=cross, due=due, div_first=float(div[i + 1]) if nights else 0.0,
                   div_after=fsum(div[i + 2:j + 1]), gross=gross, fee=fee, net=gross - fee,
                   f=None, e=None, pre_f=None, post_f=None, pre_e=None, post_e=None)
        if nights:
            _split(row, a, i, j, openings)
        result.append(row)
    return result
