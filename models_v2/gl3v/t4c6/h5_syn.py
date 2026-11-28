"""Р5-C6H5: синтетика для тестов ступеней h5 (панель RV с известной рекурсией HAR, кадр цели h5 = RV дня t + 5). Только для тестов, реальные данные не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd

COEF, IC = np.array([0.35, 0.30, 0.20]), -1.38  # сумма наклонов 0,85: неподвижная точка ln r* = IC/(1 − 0,85) ≈ −9,2


def har_next(hist: np.ndarray) -> float:
    """ln RV_{t+1} по окнам, оканчивающимся на t (hist — последние 22 значения RV): α + β·[ln RV_t, ln mean5, ln mean22]."""
    x = np.log([hist[-1], hist[-5:].mean(), hist.mean()])
    return float(IC + COEF @ x)


def make_panel(n_tick: int = 14, n_days: int = 900, sigma: float = 0.4, seed: int = 0, start: str = "2016-01-04") -> pd.DataFrame:
    """Панель (date, ticker, rv, close, rsv_neg, jump): rv_{t+1} = exp(har_next + σ·ε_t + общий рыночный шок); sigma = 0 — детерминированная рекурсия (известный ответ)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    mkt = rng.normal(0, 1, n_days)
    parts = []
    for k in range(n_tick):
        rv = np.exp(np.log(np.exp(IC / 0.15)) + 0.3 * rng.normal(size=22)).tolist()
        for t in range(22 - 1, n_days - 1):
            e = sigma * (0.7 * rng.normal() + 0.5 * mkt[t]) if sigma else 0.0
            rv.append(float(np.exp(har_next(np.array(rv[-22:])) + e)))
        rv = np.array(rv[:n_days])
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
        parts.append(pd.DataFrame({"date": dates, "ticker": f"T{k:02d}", "rv": rv, "close": close,
                                   "rsv_neg": rv * rng.uniform(0.3, 0.7, n_days), "jump": rv * rng.uniform(0, 0.2, n_days)}))
    return pd.concat(parts, ignore_index=True)


def make_frame(p: pd.DataFrame, lf_fn, h: int = 5) -> pd.DataFrame:
    """Кадр date, ticker, tp, y, lf: y = RV дня t + h строки бумаги, tp = его дата; lf = lf_fn(кадр без lf) (ndarray). Упорядочен по (date, ticker)."""
    g = p.groupby("ticker", sort=False)
    fr = pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "tp": g["date"].shift(-h), "y": g["rv"].shift(-h)}).dropna()
    fr = fr.sort_values(["date", "ticker"]).reset_index(drop=True)
    return fr.assign(lf=np.asarray(lf_fn(fr), float))


def models_for(p: pd.DataFrame) -> dict:
    """Одинаковые коэффициенты S1 для всех лет панели."""
    return {int(y): (COEF.copy(), IC) for y in p["date"].dt.year.unique()}
