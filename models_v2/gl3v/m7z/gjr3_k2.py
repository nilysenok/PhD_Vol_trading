"""Контроль к2 для GJRZ (Ж-313 п. 5, лист Р3-GJR): ряд прогнозов циклически сдвинут внутри бумаги, цель не двигается.

Спецификация — `GJR3_CARD.md`, п. 3. 20 лагов на бумагу из [252; n − 252], seed = 20261127 + h; для draw k у каждой бумаги k-й лаг.
Оценка — по всему распределению сдвинутых М17: p = (1 + #{М17 сдвинутого ≤ М17 реального}) / (1 + 20).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17

SEED0 = 20261127
NDRAW = 20
MINLAG = 252


class K2Refusal(Exception):
    """Бумага слишком коротка для лагов из [252; n − 252] или бумаг не 17 — контроль не считается."""


def draws(n: int, h: int, ti: int) -> np.ndarray:
    """NDRAW различных лагов из [MINLAG; n − MINLAG] для бумаги с номером ti (по алфавиту)."""
    if n - 2 * MINLAG + 1 < NDRAW:
        raise K2Refusal(f"строк {n}: лагов из [{MINLAG}; {n - MINLAG}] меньше {NDRAW}")
    rng = np.random.default_rng([SEED0 + h, ti])
    return rng.choice(np.arange(MINLAG, n - MINLAG + 1), size=NDRAW, replace=False)


def shifted(fr: pd.DataFrame, h: int) -> list:
    """NDRAW кадров (date, ticker, rv, f): f сдвинут циклически внутри бумаги, строки с rv <= 0 отброшены до сдвига."""
    fr = fr[fr["rv"] > 0].sort_values(["ticker", "date"]).reset_index(drop=True)
    parts = [(tk, g) for tk, g in fr.groupby("ticker", sort=True)]
    if len(parts) != m17.N_TICKERS:
        raise K2Refusal(f"бумаг {len(parts)} из {m17.N_TICKERS}")
    lags = [draws(len(g), h, ti) for ti, (_, g) in enumerate(parts)]
    out = []
    for k in range(NDRAW):
        out.append(pd.concat([g.assign(f=np.roll(g["f"].to_numpy(), -int(lags[ti][k]))) for ti, (_, g) in enumerate(parts)],
                             ignore_index=True))
    return out


def _m17(fr: pd.DataFrame, years: tuple) -> float:
    L = fr.assign(q=evalq.qlike(fr["rv"], fr["f"]), year=fr["date"].dt.year)
    return float(m17.m17(m17.per_ticker(L, ["q"], years))["q"])


def run(fr: pd.DataFrame, years: tuple, h: int) -> dict:
    """{m17_real, m17_shift (список), p, mean, min, max}; fr — date, ticker, rv, f одного ряда на scope."""
    real = _m17(fr[fr["rv"] > 0], years)
    sh = [_m17(s, years) for s in shifted(fr, h)]
    p = (1 + sum(x <= real for x in sh)) / (1 + NDRAW)
    return {"m17_real": real, "m17_shift": sh, "p": p, "mean": float(np.mean(sh)), "min": float(np.min(sh)), "max": float(np.max(sh))}
