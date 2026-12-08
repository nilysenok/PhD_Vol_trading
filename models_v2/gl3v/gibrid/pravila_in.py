"""Слой Ин (Z19, карточка К15): дни пересмотра индекса МосБиржи (`data/events.csv`, только события с датами не позже 03.02.2026).

Событие E = `data_sobytiya`; tp строки «в дне события», если tp ∈ {E, предыдущая торговая дата до E} (торговые даты — календарь ленты). Ячейка 1 «своя»: событие бумаги типов `imoex_free_float`, `imoex_vklyuchenie`,
`imoex_iskluchenie`; ячейка 2 «общая»: событие `imoex_peresmotr` (ticker «*»), бумага без своего события на этом tp. Событие входит в ячейку строки, только если `data_obyavleniya` ≤ d (дата строки).
Множители — общие для бумаг, на горизонт; оценка и применение — `pravila_ps.sloj_yacheek`. Контроль: tp строки заменён датой на 30 торговых дат раньше (событие сдвинуто на +30). Мутация (д) — `izvestno` пускает событие с `data_obyavleniya` > d.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import puti

SOBYTIYA = puti.REPO / "data/events.csv"
GRANICA = pd.Timestamp("2026-02-03")
SVOI = ("imoex_free_float", "imoex_vklyuchenie", "imoex_iskluchenie")
OBSHCHEE = "imoex_peresmotr"
SDVIG_KONTROL = 30


def zagruzit(path=SOBYTIYA, granica=GRANICA) -> pd.DataFrame:
    """События индекса: типы Ин, обе даты (`data_obyavleniya`, `data_sobytiya`) не позже `granica`."""
    e = pd.read_csv(path, usecols=["ticker", "tip", "data_obyavleniya", "data_sobytiya"], parse_dates=["data_obyavleniya", "data_sobytiya"])
    e = e[e["tip"].isin(SVOI + (OBSHCHEE,)) & (e["data_obyavleniya"] <= granica) & (e["data_sobytiya"] <= granica)]
    return e.drop_duplicates().sort_values(["data_sobytiya", "tip", "ticker"]).reset_index(drop=True)


def izvestno(obyav, d) -> np.ndarray:
    """Событие известно строке с датой прогноза d: data_obyavleniya ≤ d (мутация (д) — событие, объявленное позже d, тоже входит в ячейку)."""
    return np.asarray(obyav, "datetime64[ns]") <= np.asarray(d, "datetime64[ns]")


def daty_sobytiya(E, cal) -> np.ndarray:
    """tp «в дне события»: E (если торговая дата) и предыдущая торговая дата до E."""
    E = np.datetime64(E, "ns")
    i = int(np.searchsorted(cal, E, side="left"))
    out = [cal[i]] if i < len(cal) and cal[i] == E else []
    return np.array(out + ([cal[i - 1]] if i > 0 else []), dtype="datetime64[ns]")


def yach_in(tick, date, tp, sob: pd.DataFrame, cal, sdvig: int = 0) -> np.ndarray:
    """Ячейка Ин по строкам: 1 — своя, 2 — общая, 0 — нет. `cal` — торговые даты ленты; `sdvig` > 0 — контроль (tp сдвинут на `sdvig` торговых дат раньше; без цикла)."""
    tick, date, tp = np.asarray(tick), np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    if sdvig:
        poz = np.searchsorted(cal, tp)
        tp = np.where(poz >= sdvig, cal[np.maximum(poz - sdvig, 0)], np.datetime64("NaT"))
    svoi, obshch = np.zeros(len(tick), bool), np.zeros(len(tick), bool)
    for r in sob.itertuples():
        m = np.isin(tp, daty_sobytiya(r.data_sobytiya, cal)) & izvestno(r.data_obyavleniya, date) & ((tick == r.ticker) if r.tip in SVOI else True)
        if r.tip in SVOI:
            svoi |= m
        else:
            obshch |= m
    return np.where(svoi, 1, np.where(obshch, 2, 0))
