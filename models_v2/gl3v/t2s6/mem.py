"""T2S6: расчёты в памяти для диагностики (`dx.py`) и показателей устойчивости (`ustoj.py`): ряд движка → кадры (date, ticker, rv, f, tp), М17 по окнам, по годам и бумагам.

Ряды здесь не сохраняются (сохраняются таблицы показателей); числа считаются теми же `kal.evalu`, `common.m17`, `t2ust.calc`, что и решения (42) — одно определение метрики (Д7).
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.kal import calc as kcalc, evalu
from models_v2.gl3v.t2s6 import cal, calc, spec as S
from models_v2.gl3v.t2ust import calc as ucalc

H = S.H
DEV, ALL = tuple(range(2017, 2022)), tuple(range(2017, 2026))


def to_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица `calc.series` → кадр date, ticker, rv, f, tp (t⁺ из панели; как `t2s4.sel.raw_frames`)."""
    P = kcalc._tp_table()[["date", "ticker", f"tp{H}"]]
    m = df.rename(columns={"y": "rv", "F": "f"})[["date", "ticker", "rv", "f"]].merge(P, on=["date", "ticker"], how="left")
    if m[f"tp{H}"].isna().any():
        raise ValueError("t⁺ не найдено")
    return m.rename(columns={f"tp{H}": "tp"})


def raws(cx, cfg: calc.Cfg, seeds, years) -> list:
    """Кадры по зёрнам `seeds`."""
    return [to_raw(calc.series(cx, cfg, s, years)[0]) for s in seeds]


def loss_table(raw: list, kl: str = "KL0") -> pd.DataFrame:
    """Таблица потерь: a — версия с калибровкой `kl` (среднее потерь по зёрнам, (61)), b — без калибровки."""
    return evalu.pair_L(raw, cal.final_frames(raw, kl, "T2S6.mem", H))


def m17_of(L: pd.DataFrame, window: str) -> float:
    """М17 версии (`a`) в окне: dev — строгое t⁺ ≤ 31.12.2021, full — все строки 2017–2025."""
    Lw = evalu.window(L, H, window)
    return float(m17.m17(m17.per_ticker(Lw, ["a"], DEV if window == "dev" else ALL))["a"])


def by_year(L: pd.DataFrame, window: str = "dev") -> dict:
    yr, _ = m17.m17_by_year(evalu.window(L, H, window), ["a"], list(DEV if window == "dev" else ALL))
    return {int(y): float(yr.loc[y, "a"]) for y in yr.index}


def by_ticker(L: pd.DataFrame, window: str = "dev") -> pd.Series:
    return ucalc.q_by_ticker(evalu.window(L, H, window), "a", DEV if window == "dev" else ALL)
