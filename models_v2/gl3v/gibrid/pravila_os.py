"""Слой Ос (Z24, карточка К17): состояние «после общего скачка рынка».

Неожиданный скачок бумаги в день t — как в слое Пс круга 12 (`pravila_ps.skachki`: rv дня t не меньше 4 прогнозов цепочки Г7д горизонта 1 на этот день, прогноз сделан до дня t).
Общий скачок дня t — число РАЗНЫХ бумаг со скачком в день t не меньше 5 (из 17). Известен на закрытии t: в состояние строки с датой прогноза d входят общие скачки t ≤ d.
Ячейка строки — число торговых дат общего календаря ленты h1 от последнего общего скачка до d: 0 → 1, 1–5 → 2, 6–22 → 3, иначе слой не действует (`pravila_ps.chislo_dat` с одним календарём на все бумаги, `yach_ps`).
Множитель ячейки — общий для бумаг, свой на горизонт; оценка и стягивание — `pravila_ps.sloj_yacheek` (слой В: строки tp ≤ d₀ первой даты месяца, n/(n + 30); строки гэпа и ячеек выходных сессий не входят); множитель — к прогнозу без g².
До 252 известных дат слой не действует (оценка копится, применение — нет). Контроль: номера дат общих скачков в календаре сдвинуты на 250 (циклически).
Мутации — функции-крючки: `POROG_BUMAG` ((г) — 1), `pravila_ps.granica_izvestnosti` ((г) — скачок дня d + 1), `pravila_ps.data_ocenki` ((д) — оценка со строками tp > d), `pravila_ps.maska_primeneniya` ((е) — g² и выходные сессии).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import hvost as HV, pravila_ps as PPS

POROG_BUMAG, SDVIG_KONTROL = 5, PPS.SDVIG_KONTROL
_B = "*"  # одна общая «бумага»: календарь и состояние общие для всех бумаг


def obshchie_skachki(skach: pd.DataFrame) -> np.ndarray:
    """Даты общих скачков (по возрастанию): дни t, в которые скачок (`pravila_ps.skachki`: ticker, t) у не менее чем `POROG_BUMAG` разных бумаг."""
    n = skach.groupby("t")["ticker"].nunique()
    return np.sort(n[n >= POROG_BUMAG].index.to_numpy("datetime64[ns]"))


def chislo_bumag(skach: pd.DataFrame) -> pd.Series:
    """Число разных бумаг со скачком по дням t (все дни, где есть скачки)."""
    return skach.groupby("t")["ticker"].nunique().sort_index()


def sostoyanie(date, obsch, cal, sdvig: int = 0) -> np.ndarray:
    """k по строкам: число дат календаря `cal` от последнего известного общего скачка до d (−1 — скачка не было); `sdvig` ≠ 0 — контроль."""
    date = np.asarray(date, "datetime64[ns]")
    sk = pd.DataFrame(dict(ticker=_B, t=np.asarray(obsch, "datetime64[ns]")))
    return PPS.chislo_dat(np.full(len(date), _B), date, sk, {_B: np.asarray(cal, "datetime64[ns]")}, sdvig)


def yach_os(k) -> np.ndarray:
    """Ячейка Ос по k: 0 → 1, 1–5 → 2, 6–22 → 3, иначе 0."""
    return PPS.yach_ps(k)


def sloj_os(date, tp, rv, tid, E, E0, yach, gap, ex, nk) -> dict:
    """Множитель Ос на строках (по бумаге и дате): Э*, Э⁰*, множитель m (1 до 252 известных дат), число известных строк ячейки n, ячейка с учётом исключений. `nk` — число известных дат на строку."""
    L = PPS.sloj_yacheek(date, tp, rv, tid, E, E0, yach, gap, ex)
    m = np.where(HV.dejstvuet(nk), L["m"], 1.0)
    return dict(E=np.asarray(E, float) * m, E0=np.asarray(E0, float) * m, m=m, n=L["n"], yach=L["yach"], srab=m != 1.0)
