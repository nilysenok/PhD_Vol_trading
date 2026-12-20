"""Фиксированная AY06, часть С2 в BI03. Только числовая сверка на входах вызывающей стороны.

Настройки по AY06.json, S2, и BI03.json. Дневные цены и календарь по
dannye_tf.py:95–108,189–196 и dividendy.py:36–64. Условия по signaly.py:130–174,
229–259,284–318. Исполнение по avtomat.py:91–101,216–225,242–269.
Здесь каждая позиция определена сразу парой дат. Начисления вычисляются
через исходные цены и выплату. Зависимостей от торгового кода и файлов нет.
"""

from math import fsum, isfinite, log1p
from typing import NamedTuple

import numpy as np


_WARM = np.datetime64("2014-06-02")
_FIRST = np.datetime64("2015-03-27")
_LAST = np.datetime64("2021-12-30")
_IRAO = np.datetime64("2015-01-20")


class _Daily(NamedTuple):
    days: np.ndarray
    first: np.ndarray
    last: np.ndarray
    count: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


def _daily(bars, earliest=_WARM, *, index_close_only=False):
    stamps, high, low, close = map(np.asarray, bars)
    if stamps.ndim != 1 or any(x.shape != stamps.shape for x in (high, low, close)):
        raise ValueError("M10 shape")
    if stamps.dtype == np.dtype("int64"):
        stamps = stamps.view("datetime64[ns]")
    if stamps.dtype.kind != "M" or np.isnat(stamps).any():
        raise ValueError("M10 timestamps")
    days = stamps.astype("datetime64[D]")
    if np.any((days < _WARM) | (days > _LAST)):
        raise ValueError("M10 outside development and warmup")
    minutes = (stamps - days).astype("timedelta64[m]").astype(np.int64)
    if (stamps != days + minutes.astype("timedelta64[m]")).any() or (minutes % 10).any():
        raise ValueError("M10 grid")
    order = np.argsort(stamps)
    if np.any(np.diff(stamps[order]) == np.timedelta64(0, "ns")):
        raise ValueError("duplicate M10")
    keep = (days >= earliest) & (minutes >= 590) & (minutes < 1140)
    take = order[keep[order]]
    if take.size == 0:
        raise ValueError("no main session")
    h, l, c = (x[take].astype(float) for x in (high, low, close))
    if not np.all(np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
                  & (h >= l) & (l > 0) & (c > 0)):
        raise ValueError("invalid M10 price")
    if not index_close_only and not np.all((h >= c) & (c >= l)):
        raise ValueError("invalid M10 price")
    labels, starts, count = np.unique(days[take], return_index=True, return_counts=True)
    ends = starts + count - 1
    return _Daily(labels, minutes[take[starts]], minutes[take[ends]], count,
                  np.maximum.reduceat(h, starts), np.minimum.reduceat(l, starts), c[ends])


def _payments(stock, events):
    # Каждой выплате соответствует первое собственное закрытие после last_cum.
    amount = np.zeros(len(stock.days))
    for last_cum, payment in events:
        day = np.datetime64(last_cum, "D")
        if not _WARM <= day < _LAST:
            raise ValueError("last_cum outside development and warmup")
        value = float(payment)
        if not isfinite(value) or value <= 0:
            raise ValueError("invalid payment")
        k = stock.days.searchsorted(day, side="right")
        if 0 < k < len(amount):
            amount[k] += value
    ratio = np.zeros_like(amount)
    ratio[1:] = amount[1:] / stock.close[:-1]
    if (ratio >= 1).any():
        raise ValueError("payment reaches previous close")
    # Воздействие только следующих отсечек. Две выплаты одной отсечки уже сложены.
    factor = np.ones_like(ratio)
    factor[:-1] = np.cumprod(1.0 - ratio[:0:-1])[::-1]
    return factor, ratio


def _average(values, length):
    # Повторное суммирование каждого окна, без накопления от начала ряда.
    out = np.full(len(values), np.nan)
    for stop in range(length, len(values) + 1):
        out[stop - 1] = fsum(values[stop - length:stop]) / length
    return out


def _bands(relative):
    center = _average(relative, 50)
    below = np.zeros(len(center), dtype=bool)
    for i in np.flatnonzero(np.isfinite(center)):
        sample = relative[i - 49:i + 1]
        variance = fsum((sample - center[i]) ** 2) / 49
        below[i] = relative[i] <= center[i] - 2.5 * max(1e-12, variance ** 0.5)
    sign = np.sign(relative - center)
    cross = np.zeros(len(center), dtype=bool)
    cross[1:] = (sign[:-1] != 0) & (sign[:-1] * sign[1:] <= 0)
    return below, cross


def _signals(stock, benchmark, factor):
    close = stock.close * factor
    high, low = stock.high * factor, stock.low * factor
    previous = np.r_[close[0], close[:-1]]
    tr = np.maximum(high, previous) - np.minimum(low, previous)
    atr = _average(tr, 14)
    base = _average(atr, 50)
    calm = atr < np.where(base >= 1e-12, base, 1e-12)
    rising = close > _average(close, 200)

    # Две шкалы. Спреду нужно точное совпадение дат. Средняя индекса
    # считается по собственным 200 датам индекса, в том числе без акции.
    relative = np.full(len(close), np.nan)
    index_last = np.full(len(close), -1, dtype=int)
    _, s, b = np.intersect1d(stock.days, benchmark.days, assume_unique=True,
                             return_indices=True)
    relative[s] = np.log(close[s]) - np.log(benchmark.close[b])
    index_last[s] = benchmark.last[b]
    below, cross = _bands(relative)
    above = benchmark.close > _average(benchmark.close, 200)
    market = np.zeros(len(close), dtype=bool)
    # indikatory.izvestnyj, строки 89–103. Если следующая дата акции
    # ещё относится к той же метке индекса, для тренда берётся предыдущая.
    asof = np.searchsorted(benchmark.days, stock.days, side="right") - 1
    known = asof - np.r_[asof[:-1] == asof[1:], False]
    present = known >= 0
    market[present] = above[known[present]]
    return below & rising & market & calm, cross, index_last


def _positions(signal, cross):
    """Интервалы [покупка, продажа) в собственных наблюдаемых днях."""
    n = len(signal)
    buy = np.zeros(n, dtype=bool)
    sell = np.zeros(n, dtype=bool)
    free = 0
    for entry in np.flatnonzero(signal):
        if entry < free:
            continue
        buy[entry] = True
        deadline = min(n, entry + 5)
        crossings = np.flatnonzero(cross[entry + 1:deadline])
        free = entry + 1 + crossings[0] if crossings.size else deadline
        if free < n:
            sell[free] = True
    position = np.cumsum(buy.astype(int) - sell.astype(int))
    return buy, sell, position


def ay06(ticker, stock, index, events=()):
    """Одна бумага. stock, index — (время, high, low, close) по M10 в исходных ценах.

    Время начала бара в МСК без зоны, datetime64[ns] либо int64 наносекунд.
    Сессия [09:50, 19:00), включая 18:50 при наличии. events — проверенные
    пары (last_cum, dps_v_cenah) для этой бумаги с godna_korr=1.

    Выход содержит собственные даты days (datetime64[D]) после прогрева.
    first, last, index_last — минуты начала баров, пропуск индекса равен −1.
    raw — исходное закрытие, close — скорректированное. gro, kom, net — доли
    на бумагу до веса 1,4, усреднения по 17 и умножения на номинал.
    """
    a = _daily(stock, _IRAO if ticker == "IRAO" else _WARM)
    # The market filter and log spread use only raw official closing values.
    # The calling audit pins and reports all twelve M10 envelope violations.
    b = _daily(index, index_close_only=True)
    factor, ratio = _payments(a, events)
    signal, cross, index_last = _signals(a, b, factor)
    buy, sell, poz = _positions(signal, cross)
    # На первом дне учтён возможный перенос, денежные строки прогрева исключены.
    start = a.days.searchsorted(_FIRST)
    gro = np.zeros(len(a.days))
    for i in np.flatnonzero(poz[:-1]) + 1:
        if i >= start:
            gro[i] = np.log(a.close[i] / a.close[i - 1]) + log1p(ratio[i])
    kom = (buy.astype(int) + sell.astype(int)) / 2000.0
    rows = dict(days=a.days, count=a.count, first=a.first, last=a.last, index_last=index_last,
                raw=a.close, close=a.close * factor, factor=factor,
                dv=np.log1p(ratio) + np.log1p(-ratio), signal=signal, cross=cross,
                buy=buy, sell=sell, poz=poz, gro=gro, kom=kom, net=gro - kom)
    return {key: values[start:].copy() for key, values in rows.items()}
