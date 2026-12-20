"""Хронология меток M10 по BI03_HISTORY.md, раздел BF02.

Доступны только datetime, sessiya и внешняя маска дат. F, E и T обозначают
метки первого, второго и десятого собственных баров. Одновременность означает
одинаковое начало интервала M10. Очерёдность сделок внутри него неизвестна.

По сетке из 55 мест десять наблюдений уже есть на T, либо после 46-го
пропуска их уже нельзя набрать. Для пропуска точное отсутствие известно
к концу интервала при полном потоке без задержек. Для присутствующего бара
начало интервала даёт оптимистическую границу, конец даёт время готовности
бара в том же предположении. Доступность реального сообщения часы не доказывают.
"""

import numpy as np


_WARM = np.datetime64("2014-06-02")
_START = np.datetime64("2015-03-27")
_END = np.datetime64("2021-12-30")
_OPEN = 590
_CLOSE = 1140
_LENGTH = (_CLOSE - _OPEN) // 10
_DUE = (14 * 60 - _OPEN) // 10


def _calendar(frame, days):
    stamps = np.asarray(frame["datetime"])
    if stamps.ndim != 1 or stamps.dtype.kind != "M" or np.isnat(stamps).any():
        raise ValueError("naive Moscow timestamps required")
    dates = stamps.astype("datetime64[D]")
    if ((dates < _WARM) | (dates > _END)).any():
        raise ValueError("date outside development and warmup")
    minute = (stamps - dates).astype("timedelta64[m]").astype(np.int64)
    if (stamps != dates + minute.astype("timedelta64[m]")).any() or (minute % 10).any():
        raise ValueError("invalid M10 time")
    main = (minute >= _OPEN) & (minute < _CLOSE)
    if not np.array_equal(main, np.asarray(frame["sessiya"]) == "osnovnaya"):
        raise ValueError("session disagrees with time")
    dates = dates[main]
    slot = (minute[main] - _OPEN) // 10
    row = np.minimum(days.searchsorted(dates), len(days) - 1)
    used = days[row] == dates
    present = np.zeros((len(days), _LENGTH), dtype=bool)
    present[row[used], slot[used]] = True
    if present.sum() != used.sum():
        raise ValueError("duplicate M10 in requested calendar")
    return present


def _count(mask):
    return int(np.count_nonzero(mask))


def _hist(values, clock=True):
    keys, counts = np.unique(values, return_counts=True)
    result = {}
    for k, n in zip(keys.tolist(), counts.tolist()):
        if clock:
            h, m = divmod(_OPEN + 10 * k, 60)
            k = f"{h:02}:{m:02}"
        result[str(k)] = n
    return result


def _visibility(select, first, second, ten, ready):
    """Доли восстанавливаются по счётчикам. Отсутствующее F не видно ни на одном E."""
    last17 = first.max(axis=1, keepdims=True)
    latest = np.where(first < _LENGTH, first, -1).max(axis=1, keepdims=True)
    latest_ten = np.where(ten < _LENGTH, first, -1).max(axis=1, keepdims=True)
    visible = select & (last17 <= second)
    strict = select & (last17 < second)
    late = select & (latest > second)
    # На каждом E считаем чужие открытия и ещё не определившиеся длины дней.
    before_e = second[:, :, None]
    unseen = (first[:, None, :] > before_e).sum(axis=2)
    unknown = (ready[:, None, :] > before_e).sum(axis=2)
    others = unknown - (ready > second)
    return dict(
        pairs=_count(select),
        days=_count(select.any(axis=1)),
        second=_hist(second[select]),
        all17_before=_count(strict),
        all17_same_slot=_count(select & (last17 == second)),
        all17_by=_count(visible),
        all_observed_by=_count(select & (latest <= second)),
        some_later_open=_count(late),
        some_later_open_with_ten=_count(select & (latest_ten > second)),
        days_some_all17_by=_count(visible.any(axis=1)),
        days_every_all17_by=_count(visible.any(axis=1) & (~select | visible).all(axis=1)),
        days_some_later_open=_count(late.any(axis=1)),
        days_every_later_open=_count(late.any(axis=1) & (~select | late).all(axis=1)),
        unseen_firsts=_hist(unseen[select], False),
        other_lengths_unknown=_hist(others[select], False),
        all_lengths_known=_count(select & (unknown == 0)),
        own_length_unknown=_count(select & (ready > second)),
    )


def _summary(mask, names):
    seen = mask.cumsum(axis=2, dtype=np.int8)
    n = seen[:, :, -1]
    first = np.where(n > 0, mask.argmax(axis=2), _LENGTH)
    second = np.where(n >= 2, (seen == 2).argmax(axis=2), _LENGTH)
    enough = n >= 10
    ten = np.where(enough, (seen == 10).argmax(axis=2), _LENGTH)
    missed = np.arange(1, _LENGTH + 1, dtype=np.int8) - seen
    impossible = (missed == _LENGTH - 9).argmax(axis=2) + 1
    earliest = np.where(enough, ten, impossible)
    completed = np.where(enough, ten + 1, impossible)
    all17 = (n > 0).all(axis=1)
    latest = np.where(n > 0, first, -1).max(axis=1)
    late = (first > 1) & (n > 0)
    missing = ~mask[:, :, _DUE]
    affected = missing & enough
    return dict(
        days=len(n), pairs=int(n.size), bars=int(n.sum()),
        no_bar=_count(n == 0), one_bar=_count(n == 1),
        two_to_nine=_count((n >= 2) & ~enough), ten_plus=_count(enough),
        days_no_bar=_count(latest == -1), days_all17=_count(all17),
        days_all17_ten=_count(enough.all(axis=1)),
        first=_hist(first[n > 0]),
        first_after_1000=_count(late), days_first_after_1000=_count(late.any(axis=1)),
        last_first_observed=_hist(latest[latest >= 0]),
        last_first_17=_hist(latest[all17]),
        tenth=_hist(ten[enough]),
        first_before_tenth=_count(enough & (first < ten)),
        second_before_tenth=_count(enough & (second < ten)),
        tenth_minus_second_minutes=_hist(10 * (ten[enough] - second[enough]), False),
        all_lengths_earliest=_hist(earliest.max(axis=1)),
        all_lengths_completed=_hist(completed.max(axis=1)),
        at_second=_visibility(n >= 2, first, second, ten, earliest),
        at_second_ten=_visibility(enough, first, second, ten, earliest),
        missing_1400=_count(missing),
        missing_1400_present=_count(missing & (n > 0)),
        missing_1400_ten=_count(affected),
        missing_1400_ten_second_before=_count(affected & (second < _DUE)),
        days_missing_1400=_count(missing.any(axis=1)),
        days_missing_1400_ten=_count(affected.any(axis=1)),
        by_name={
            name: dict(no_bar=_count(n[:, j] == 0), ten_plus=_count(enough[:, j]),
                       first_after_1000=_count(late[:, j]), missing_1400=_count(missing[:, j]),
                       missing_1400_ten=_count(affected[:, j]))
            for j, name in enumerate(names)
        },
    )


def timing(panel, days, bf_active):
    """Сводки all по всем датам и active по отмеченным извне.

    Пары здесь означают даты × имена. at_second охватывает все имеющиеся E,
    at_second_ten ограничивает их ретроспективно днями с ≥10 барами этой
    бумаги. В all17_before последняя F строго раньше E, all17_by включает
    равенство. all_observed_by исключает из требования пустые имена.
    days_some и days_every описывают хотя бы одно и все рассматриваемые E
    в пределах даты, с непустым знаменателем. Не устанавливают состав сделок.
    """
    dates = np.asarray(days)
    chosen = np.asarray(bf_active)
    if len(panel) != 17 or any(not isinstance(key, str) or not key for key in panel):
        raise ValueError("17 instruments required")
    if (dates.ndim != 1 or dates.size == 0 or dates.dtype != np.dtype("datetime64[D]")
            or np.isnat(dates).any() or dates[0] < _START or dates[-1] > _END
            or np.any(dates[1:] <= dates[:-1])):
        raise ValueError("invalid calendar")
    if chosen.dtype.kind != "b" or chosen.shape != dates.shape:
        raise ValueError("boolean daily mask required")
    names = sorted(panel)
    grid = np.stack([_calendar(panel[name], dates) for name in names], axis=1)
    return {"all": _summary(grid, names), "active": _summary(grid[chosen], names)}
