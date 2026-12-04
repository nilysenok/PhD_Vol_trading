"""Оценка теста 2019: QLIKE шкалы О (`common.evalq`), М17 = среднее по 17 бумагам QLIKE бумаги; для рядов с зёрнами потеря строки усредняется по зёрнам (как `kal.evalu.pair_L`).

Вид (а) — М17, вид (б) — пул строк. Года нет: оценивается ровно переданный набор строк (год 2019 с известной целью в пределах чтения).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.common.m17 import N_TICKERS
from models_v2.gl3v.t3 import c2final


def loss_rows(frames, how: str = "loss") -> pd.DataFrame:
    """Строки (date, ticker, rv, L); frames — кадр или список кадров по зёрнам (date, ticker, rv, f) с одинаковыми ключами.

    how = «loss»: L — среднее QLIKE по зёрнам (определение UPR8 / h5 и общего ряда `ITOG_2019.csv` для h5); «geo»: сначала ряд геометрического среднего прогнозов зёрен
    (`lgbm_h1a.metrics.geo` = `t3.c2final.geo`), затем QLIKE ряда — определение h1 (листы H1A / H1B / H1F, ворота, ITOG_2019.csv). Один кадр — обе свёртки совпадают.
    """
    if how not in ("loss", "geo"):
        raise ValueError(f"свёртка зёрен {how!r}: допустимы loss | geo")
    fr = [frames] if isinstance(frames, pd.DataFrame) else list(frames)
    if how == "geo" and len(fr) > 1:
        fr = [c2final.geo(fr)]
    L = evalq.align({f"s{i}": f for i, f in enumerate(fr)})
    names = [f"s{i}" for i in range(len(fr))]
    out = L[["date", "ticker", "rv"]].copy()
    out["L"] = L[names].mean(axis=1).to_numpy()
    return out


def m17(L: pd.DataFrame) -> tuple:
    """(М17, пул, число строк, таблица по бумагам); бумаг не 17 — отказ."""
    if not np.isfinite(L["L"].to_numpy()).all():
        raise ValueError("потеря не конечна")
    by = L.groupby("ticker")["L"].agg(["mean", "size"])
    if len(by) != N_TICKERS:
        raise ValueError(f"бумаг {len(by)} из {N_TICKERS}")
    return float(by["mean"].mean()), float(L["L"].mean()), int(len(L)), by.rename(columns={"mean": "qlike", "size": "n"})


def vs_goal_pct(value: float, goal: float) -> float:
    """К цели, % (знак таблицы владельца): (значение − цель) / цель · 100; минус — лучше цели (значение ниже)."""
    return 100.0 * (value - goal) / goal


def to_goal_pct(value: float, goal: float) -> float:
    """К цели, %: плюс — лучше цели (значение ниже цели): (цель − значение) / цель · 100."""
    return 100.0 * (goal - value) / goal


def bar(goal: float, step: str) -> float:
    """Планка: «5» — цель + 5 %, «2» — цель + 2 %, «0» — цель (≤)."""
    return goal * {"5": 1.05, "2": 1.02, "0": 1.0}[step]
