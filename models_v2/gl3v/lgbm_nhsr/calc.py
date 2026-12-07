"""Расчёт сравнения на одних и тех же строках. Определения — только импорт (второго нет):
потеря QLIKE — `common.evalq`; М17 — `common.m17`; DM — `lgbm_srav.calc.window_row` → `stat.core.dm_m17`
(D_t по М17, Ньюи–Уэст–Бартлетт, лаг h−1+⌈4(T/100)^(2/9)⌉, поправка HLN, t Стьюдента T−1; p двустороннее).
Знак: a — первая модель; плюс — a точнее (разность % = 100·(1 − M17_a/M17_b), DM > 0).
"""
from __future__ import annotations

import pandas as pd

from ..common import evalq, m17
from ..lgbm_srav import calc as srav
from . import spec
from .spec import SravError


def common_keys(groups: list) -> pd.MultiIndex:
    """Пересечение ключей (date, ticker; rv > 0) по всем кадрам всех рядов."""
    return srav.common_keys([d for g in groups for d in g])


def fact_drv(groups: list, ref: pd.DataFrame, keys: pd.MultiIndex) -> tuple[float, float]:
    return srav.fact_diff([d for g in groups for d in g], ref, keys)


def pair_L(fa: list, fb: list, keys: pd.MultiIndex, tp: pd.DataFrame) -> pd.DataFrame:
    """Потери пары на `keys`: a, b — среднее потерь зёрен; tp — дата цели из ряда HAR-J (чтение Б). Ключи рядов обязаны совпасть (evalq.align)."""
    fr = {f"a{i}": srav.cut(d, keys) for i, d in enumerate(fa)} | {f"b{i}": srav.cut(d, keys) for i, d in enumerate(fb)}
    L = evalq.align(fr)
    L["a"] = L[[f"a{i}" for i in range(len(fa))]].mean(axis=1)
    L["b"] = L[[f"b{i}" for i in range(len(fb))]].mean(axis=1)
    t = tp.drop_duplicates(["date", "ticker"]).set_index(["date", "ticker"])["tp"]
    L["tp"] = t.reindex(pd.MultiIndex.from_frame(L[["date", "ticker"]])).to_numpy()
    if L["tp"].isna().any():
        raise SravError("у строк пары нет даты цели в ряду HAR-J")
    return L[["date", "ticker", "rv", "year", "tp", "a", "b"]]


def own_m17(frames: list) -> float:
    return srav.own_m17(frames)


def rows(L: pd.DataFrame, h: int, windows: dict, readings: tuple = ("A", "B")) -> list:
    """Строки окон и чтений. Б — дата цели ≤ 31.12.2025. Отказ, если в окне нет строк какого-то года (calc.window_row)."""
    out = []
    for w, years in windows.items():
        for r in readings:
            Lw = L if r == "A" else L[L["tp"] <= spec.B_END]
            x = srav.window_row(Lw.drop(columns="tp"), years, h)
            out.append({"window": w, "reading": r, "n_rows": x["n_rows"], "T": x["T"], "lag": x["lag"], "m17_a": x["m17_lgbm"], "m17_b": x["m17_harj"],
                        "diff_pct": -x["diff_pct"], "dm": x["dm_hln"], "p2": x["p2"], "tickers_better": x["tickers_better"],
                        "tickers_total": x["tickers_total"], "years_better": x["years_better"], "years_total": x["years_total"]})
    return out


def by_year(L: pd.DataFrame, years: tuple) -> pd.DataFrame:
    """М17 по годам (чтение А) обеих моделей и разность %."""
    yr, _ = m17.m17_by_year(L, ["a", "b"], list(years))
    yr["diff_pct"] = 100.0 * (1.0 - yr["a"] / yr["b"])
    return yr
