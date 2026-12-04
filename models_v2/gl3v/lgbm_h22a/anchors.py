"""Якоря долгого уровня бумаги из панели RV: скользящие окна по сессиям СВОЕЙ бумаги, строго по день d включительно."""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 22
WIN_M, WIN_G, MINOBS = 252, 504, 126


def roll_anchors(P: pd.DataFrame, win_m: int = WIN_M, win_g: int = WIN_G, minobs: int = MINOBS) -> pd.DataFrame:
    """P: date, ticker, rv. Возвращает копию P (по бумаге и дате) со столбцами am — среднее RV за win_m сессий бумаги,
    ag — геометрическое среднее RV за win_g сессий (не меньше minobs наблюдений); окно заканчивается строкой d."""
    P = P.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker", sort=False)
    P["am"] = g["rv"].transform(lambda s: s.rolling(win_m, min_periods=minobs).mean())
    P["_lr"] = np.log(P["rv"].where(P["rv"] > 0))
    P["ag"] = np.exp(P.groupby("ticker", sort=False)["_lr"].transform(lambda s: s.rolling(win_g, min_periods=minobs).mean()))
    return P.drop(columns="_lr")


def pairs_of(P: pd.DataFrame, h: int = H) -> pd.DataFrame:
    """Дата цели t⁺ и факт цели y = RV на h сессий бумаги вперёд (только для закрытия пар; в якоря не входят)."""
    g = P.groupby("ticker", sort=False)
    return P.assign(tp=g["date"].shift(-h), y=g["rv"].shift(-h))
