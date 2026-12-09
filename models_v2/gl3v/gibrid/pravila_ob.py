"""Слой Об (Z32, карточка К20, часть В): состояние «всплеск объёма торгов».

Ячейка строки (бумага, дата прогноза d): признак `vsplesk` дня d (`obem.priznak`: u_d строго выше расширяющегося квантиля 0,90 значений u по всем бумагам и датам ≤ d; u_d — по объёму дня d и 22 предыдущих торговых дней бумаги); иначе слой не действует.
Множитель ячейки — общий для бумаг, свой на горизонт; оценка и стягивание — `pravila_ps.sloj_yacheek` (слой В: строки tp ≤ d₀ первой даты месяца, среднее rv/Э⁰ по бумагам, n/(n + 30); строки гэпа и ячеек выходных сессий не входят); множитель — к Э и Э⁰ (слагаемое g² не трогается), далее ДК и В4.
Правила «до 252 дат» нет. Мутация (в) — крючок `pravila_ps.data_ocenki` (оценка со строками tp > d); мутации (а), (б), (г) — крючки `obem.kvantili`, `obem.okno_mediany`, `obem.obem_dnya`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_ps as PPS

YACHEJKA = 1  # единственная ячейка слоя (код для `pravila_v.mnozhiteli`)


def yacheiki(tickers, date, P: pd.DataFrame, kontrol: bool = False) -> np.ndarray:
    """Код ячейки по строкам: 1 — всплеск, 0 — нет (в том числе u ещё не определён). Строка (бумага, дата), которой нет в таблице признака, — отказ (подстановок нет)."""
    s = P.set_index(["ticker", "date"])["vsplesk_k" if kontrol else "vsplesk"]
    v = s.reindex(pd.MultiIndex.from_arrays([np.asarray(tickers), pd.DatetimeIndex(np.asarray(date, "datetime64[ns]"))])).to_numpy()
    if np.isnan(v.astype(float)).any():
        raise ValueError("у строк ленты нет признака объёма: дата строки вне ряда объёма бумаги")
    return np.where(v.astype(int) == 1, YACHEJKA, 0)


def sloj_ob(date, tp, rv, tid, E, E0, yach, gap, ex) -> dict:
    """Множитель Об на строках (по бумаге и дате): Э*, Э⁰*, множитель m, число известных строк ячейки n на строку, ячейка с учётом исключений, srab — множитель ≠ 1."""
    L = PPS.sloj_yacheek(date, tp, rv, tid, E, E0, yach, gap, ex)
    return dict(E=L["E"], E0=L["E0"], m=L["m"], n=L["n"], yach=L["yach"], srab=L["m"] != 1.0)
