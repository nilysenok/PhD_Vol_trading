"""Р8-K1: контроли ступени S-K1 (карточка `K1_CARD.md`, разд. 3, 6). Все — над теми же строками и тем же слоем, меняется только событие.

- K1m1 / K1p1 — дата гэпа −1 / +1 сессия общего календаря (класс № 34), g² тот же; сдвиг по индексу календаря, событие за краем отбрасывается (без `np.roll`, без переноса — мутант № 12);
- K1p — событие на +10 сессий своей бумаги (`t4c5.events.shift_sessions`);
- C2k (к2) — событие в случайный день того же года своей бумаги (`t4c5.events.permute_in_year`), seed 1…19;
- CTk (кT) — бумаги событий переставлены внутри года гэпа; доходность DPS/P(гэп − 1) события сохраняется, DPS пересчитан под цену новой бумаги, seed 1…19.
Печатаются p = (1 + #{М17_перест ≤ М17_K1})/20 (решение в R1 не входит)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import events as EV

N_PERM = 19
SHIFT_PLACEBO = EV.SHIFT_P


def shift_gap(ev: pd.DataFrame, cal: np.ndarray, k: int) -> pd.DataFrame:
    """Дата гэпа на k сессий общего календаря; индекс вне календаря — событие отброшено (никакого переноса через край)."""
    j = np.searchsorted(cal, ev["gap"].to_numpy("datetime64[ns]")) + k
    ok = (j >= 0) & (j < len(cal))
    return ev[ok].assign(gap=pd.DatetimeIndex(cal[j[ok]])).reset_index(drop=True)


def placebo(ev: pd.DataFrame, cal_t: dict) -> pd.DataFrame:
    return EV.shift_sessions(ev, cal_t, SHIFT_PLACEBO)


def permute_year(ev: pd.DataFrame, cal_t: dict, seed: int) -> pd.DataFrame:
    return EV.permute_in_year(ev, cal_t, seed)


def permute_tickers(ev: pd.DataFrame, close: pd.DataFrame, cal: np.ndarray, seed: int) -> pd.DataFrame:
    """кT: внутри года гэпа бумаги событий переставлены; DPS новой бумаги = q·P(гэп − 1), q = DPS/P(гэп − 1) исходного события; события без цены отброшены."""
    rng = np.random.default_rng(seed)
    cl = close.set_index(["ticker", "date"])["close"]
    prev = pd.DatetimeIndex(cal[np.searchsorted(cal, ev["gap"].to_numpy("datetime64[ns]")) - 1])
    q = np.array([r.dps / cl.get((r.ticker, p), np.nan) for r, p in zip(ev.itertuples(index=False), prev)])
    out = ev.assign(q=q, prev=prev).copy()
    for _, idx in out.groupby(out["gap"].dt.year).groups.items():
        idx = np.asarray(idx)
        out.loc[idx, "ticker"] = out.loc[idx, "ticker"].to_numpy()[rng.permutation(len(idx))]
    out["dps"] = [r.q * cl.get((r.ticker, r.prev), np.nan) for r in out.itertuples(index=False)]
    return out[np.isfinite(out["dps"])][ev.columns].reset_index(drop=True)


def p_perm(m17_perm: list, m17_k1: float) -> float:
    """p = (1 + #{М17 перестановки ≤ М17 K1})/(n + 1)."""
    return (1 + sum(x <= m17_k1 for x in m17_perm)) / (len(m17_perm) + 1)
