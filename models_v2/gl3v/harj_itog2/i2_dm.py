"""HARJ-ITOG2: отличие версии от базовой K11.Jl15 тестом Дибольда — Мариано по файлам дневных потерь (блок 8, оговорки пакета версии). Потери версии — файлы `ryady/HARJ_ID_POTERI_*` (строки `v_m17`, чтение А), потери базовой —
`ITOG2/ryady/HARJ_K11.Jl15_POTERI_*` (24 файла рядов и потерь базовой не меняются). Ряд d_t = потеря базовой − потеря версии; статистика > 0 — версия лучше (потеря меньше). Два варианта окон: «карточка» (d_t — среднее по бумагам даты, лаг h − 1, HLN)
и «проект» (`stat/core.py`: D_t = Σ_i d/(17·n_i), лаг h − 1 + ⌈4·(T/100)^{2/9}⌉, HLN); p двусторонний (5 %). Функции теста — `harj_okno.ok_dm` (импорт внутри функции: `harj_okno` сам импортирует `harj_itog2`), не копии.
Вырожденный ряд (версия равна базовой) — статистика и p пусты («—»). Без поправки на множественность: три горизонта × два варианта × два окна."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import i2_poteri as PT, i2_spec as S

ALPHA = 0.05
KINDS = (("full", "full 2017–2025"), ("T2019", "тест 2019"))
VARIANTS = ("карточка", "проект")
COLS = ["окно", "h", "вариант", "дат", "лаг", "разность_М17", "DM_HLN", "p", "версия_лучше_в_годах", "лет", "общих_строк"]


def common_rows(version: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Общие строки (бумага, дата) двух файлов потерь в чтении А: столбцы `ticker, date, year, a` (версия), `b` (базовая); строки с `rv ≤ 0` не входят (`v_m17`)."""
    pick = lambda d, c: d[d["v_m17"]][["ticker", "date", "god", "loss"]].rename(columns={"loss": c})  # noqa: E731
    m = pick(version, "a").merge(pick(base, "b").drop(columns="god"), on=["ticker", "date"], how="inner", validate="one_to_one")
    return m.rename(columns={"god": "year"}).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def years_better(L: pd.DataFrame):
    """(лет, где М17 года версии ниже базовой; лет всего): М17 года — среднее по бумагам среднего QLIKE бумаги в году."""
    g = L.groupby(["year", "ticker"])[["a", "b"]].mean().groupby("year").mean()
    return int((g["a"] < g["b"]).sum()), int(len(g))


def one(L: pd.DataFrame, h: int, variant: str) -> dict:
    """Строка таблицы: статистика HLN, p, лаг, число дат и разность М17 (сумма ряда D_t = М17 базовой − М17 версии)."""
    from models_v2.gl3v.harj_okno import ok_dm as DM  # noqa: PLC0415

    r = DM.card(L, h) if variant == "карточка" else DM.project(L, h)
    if variant == "проект":
        from models_v2.gl3v.stat import core as C  # noqa: PLC0415

        diff = float(C.d_series(L).sum())
    else:
        diff = float((L["b"] - L["a"]).groupby(L["ticker"]).mean().mean())
    return {"дат": int(r["T"]), "лаг": int(r["lag"]), "разность_М17": diff, "DM_HLN": r["dm_hln"], "p": r["p2"]}


def table(vers: dict, ref: str = None) -> pd.DataFrame:
    """`vers` — {(вид, h): кадр потерь версии (`i2_poteri.frame`)}; сравниваемая версия `ref` (по умолчанию базовая K14.W62; для пакета самой базовой — K11.Jl15) читается из `ITOG2/ryady/`. Строки: окно × h × вариант."""
    from . import i2_vers_info as VI  # noqa: PLC0415

    ref = ref or VI.BASE
    rows = []
    for kind, label in KINDS:
        for h in S.HORIZONS:
            L = common_rows(vers[(kind, h)], PT.read(kind, h, "parquet", vid=ref))
            yb = years_better(L) if kind == "full" else (None, None)
            for v in VARIANTS:
                rows.append({"окно": label, "h": h, "вариант": v, **one(L, h, v), "версия_лучше_в_годах": yb[0], "лет": yb[1], "общих_строк": int(len(L))})
    return pd.DataFrame(rows, columns=COLS).astype({"версия_лучше_в_годах": "Int64", "лет": "Int64"})  # у теста 2019 лет по годам нет (пусто)


def verdict(p: float, mean: float) -> str:
    if not np.isfinite(p):
        return "—"
    return "нет" if p >= 0.05 else ("версия лучше" if mean > 0 else "версия хуже")
