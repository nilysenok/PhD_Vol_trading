"""Данные рисунков: из таблиц М17 в строки FIG/<рис>.csv. Чисел здесь нет — значения берутся из `Tables`."""
from __future__ import annotations

from dataclasses import dataclass

from . import spec, tables
from .tables import NoSeries, Tables

COLS = ("fig", "series", "x", "window", "series_key", "n_rows", "M17", "D1", "print_key", "M17_print", "D1_print")
BY_YEAR = "по годам"


@dataclass(frozen=True)
class FigData:
    fig: spec.Fig
    rows: list  # словари со столбцами COLS
    notes: list  # строки-оговорки (подстановка ряда, укороченный период)
    keys: dict  # ряд рисунка -> ключ ряда М17


def _row(fig, series, x, window, key, n, m, d, pkey, pm, pd_):
    return dict(zip(COLS, (fig.num, series, x, window, key, n, m, d, pkey, pm, pd_)))


def _window_series(t: Tables, model: str) -> tuple:
    """Ряд модели на окне рисунков по всем h (один ключ для всех h): (ключ, {h: строка}, печатный ключ, {h: строка})."""
    key, cur = tables.pick(t, model, lambda k: {h: tables.window_row(t, k, h, spec.WINDOW) for h in spec.HS})
    pkey = spec.PRINT_T19[model]
    return key, cur, pkey, {h: tables.window_row(t, pkey, h, spec.WINDOW_PRINT) for h in spec.HS}


def _note_of(model: str, key: str) -> list:
    return [f"{model}: {spec.NOTE[key]}"] if key in spec.NOTE else []


def _window_rows(fig, t: Tables, models: tuple, hs: tuple) -> tuple:
    rows, notes, keys = [], [], {}
    for m in models:
        key, cur, pkey, prt = _window_series(t, m)
        keys[m] = key
        notes += _note_of(m, key)
        for h in hs:
            rows.append(_row(fig, m, h, spec.WINDOW, key, int(cur[h]["n_rows"]), float(cur[h]["M17"]), float(cur[h]["D1"]),
                             pkey, float(prt[h]["M17"]), float(prt[h]["D1"])))
    return rows, notes, keys


def _category_rows(fig, base: list) -> list:
    """Категория = среднее по входящим в неё моделям (М17, D1 и печатные — каждое отдельно)."""
    out = []
    for cat, members in spec.CATEGORIES:
        for h in spec.HS:
            part = [r for r in base if r["series"] in members and r["x"] == h]
            if len(part) != len(members):
                raise NoSeries(f"{cat} h={h}: моделей {len(part)} вместо {len(members)}")
            mean = {c: sum(r[c] for r in part) / len(part) for c in ("M17", "D1", "M17_print", "D1_print")}
            out.append(_row(fig, cat, h, spec.WINDOW, "+".join(r["series_key"] for r in part), None, mean["M17"], mean["D1"],
                            "+".join(r["print_key"] for r in part), mean["M17_print"], mean["D1_print"]))
    return out


def _sorted(rows: list) -> list:
    """Порядок рядов — по среднему QLIKE по горизонтам по возрастанию (как в старых скриптах), при равенстве — по имени."""
    avg = {}
    for r in rows:
        avg.setdefault(r["series"], []).append(r["M17"])
    order = sorted(avg, key=lambda s: (sum(avg[s]) / len(avg[s]), s))
    return sorted(rows, key=lambda r: (order.index(r["series"]), r["x"]))


def _year_rows(fig, t: Tables) -> tuple:
    rows, notes, keys = [], [], {}
    for m in fig.models:
        key, cur = tables.pick(t, m, lambda k: tables.year_rows(t, k, fig.h, spec.YEARS))
        pkey = spec.PRINT_YEAR[m]
        prt = tables.year_rows(t, pkey, fig.h, spec.YEARS)
        keys[m] = key
        notes += _note_of(m, key)
        first, last = min(cur), max(cur)
        if (first, last) != (spec.YEARS[0], spec.YEARS[-1]):
            notes.append(f"{m}: годы {first}–{last}")
        for y, r in sorted(cur.items()):
            p = prt.get(y)
            rows.append(_row(fig, m, y, BY_YEAR, key, int(r["n_rows"]), float(r["M17"]), float(r["pooled_year"]), pkey,
                             None if p is None else float(p["M17"]), None if p is None else float(p["pooled_year"])))
    return rows, notes, keys


def build(fig: spec.Fig, t: Tables) -> FigData:
    if fig.kind == "lines":
        rows, notes, keys = _year_rows(fig, t)
        return FigData(fig, rows, notes, keys)
    models = tuple(m for _, ms in spec.CATEGORIES for m in ms) if fig.categories else fig.models
    hs = spec.HS if fig.h is None else (fig.h,)
    rows, notes, keys = _window_rows(fig, t, models, hs)
    if fig.categories:
        rows = _category_rows(fig, rows)
    if fig.sort:
        rows = _sorted(rows)
    return FigData(fig, rows, list(dict.fromkeys(notes)), keys)


def build_all(t: Tables) -> list:
    return [build(f, t) for f in spec.FIGS]
