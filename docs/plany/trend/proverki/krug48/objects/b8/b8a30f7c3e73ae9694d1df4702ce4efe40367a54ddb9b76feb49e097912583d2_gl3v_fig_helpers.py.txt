"""Синтетические сводки М17 для тестов генератора рисунков: значение каждой ячейки — известная функция (ключ, h, год)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.fig import spec, tables

KEYS = ["t1_final", "t2", "t3", "t4_f", "gjr", "gjrz", "lstm", "gru"] + list(spec.PRINT_T19.values()) + list(spec.PRINT_YEAR.values())
HS = spec.HS
FULL_YEARS = list(range(2017, 2027))
DEV_ONLY = {"t4_f"}


def val(key: str, h: int, year: int | None = None) -> float:
    # перестановка (3·i mod 8): значения рядов не идут в порядке SERIES_ORDER, иначе сортировка рисунка 3.6 не отличима от её отсутствия
    return round(0.2 + 0.07 * ((3 * KEYS.index(key)) % 8) + 0.013 * HS.index(h) + (0.001 * (year - 2016) if year else 0.0), 6)


def d1(key: str, h: int, year: int | None = None) -> float:
    return round(val(key, h, year) + 0.5, 6)


def _all_rows(skip: set, tick: int) -> list:
    rows = []
    for k in KEYS:
        if k in skip:
            continue
        for h in HS:
            for w in ("y2019", "test2019"):
                rows.append(dict(model=k, label=k, h=h, window=w, status="ок", n_rows=4284, n_tickers=tick, M17=val(k, h, 2019),
                                 D1=d1(k, h, 2019)))
    return rows


def _year_rows(skip: set, tick: int, drop: tuple | None) -> list:
    rows = []
    for k in KEYS:
        if k in skip:
            continue
        for h in HS:
            for y in (FULL_YEARS[:5] if k in DEV_ONLY else FULL_YEARS):
                if drop == (k, h, y):
                    continue
                rows.append(dict(model=k, h=h, year=y, n_rows=4000 + y, n_tickers=tick, M17=val(k, h, y), pooled_year=d1(k, h, y)))
    return rows


def make(tmp: Path, with_gjrz: bool = False, drop: tuple | None = None, tick: int = 17) -> tuple:
    """Пишет M17_ALL.csv, M17_YEAR.csv, TAB_FIG_SERIES.csv в tmp; возвращает (m17_dir, tab_dir)."""
    m, t = tmp / "m17", tmp / "tab"
    m.mkdir(parents=True, exist_ok=True)
    t.mkdir(parents=True, exist_ok=True)
    skip = set() if with_gjrz else {"gjrz"}
    pd.DataFrame(_all_rows(skip, tick)).to_csv(m / "M17_ALL.csv", index=False)
    pd.DataFrame(_year_rows(skip, tick, drop)).to_csv(m / "M17_YEAR.csv", index=False)
    figser = [{"рисунок": "3.8", "модель": "Гибрид", "h": 5, "макс_расхождение_по_годам": 0.4212, "год_макс": 2022,
               "ряд_рисунка_= сохранённому (допуск 0,0006)": "нет"},
              {"рисунок": "3.7", "модель": "HAR-J", "h": 1, "макс_расхождение_по_годам": 0.0005, "год_макс": 2017,
               "ряд_рисунка_= сохранённому (допуск 0,0006)": "да"}]
    pd.DataFrame(figser).to_csv(t / "TAB_FIG_SERIES.csv", index=False)
    return m, t


def load(tmp: Path, **kw) -> tables.Tables:
    m, t = make(tmp, **kw)
    return tables.load(m, t)


def snapshot(d: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(d.glob("*"))} if d.exists() else {}
