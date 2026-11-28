"""Р5-C5H1: синтетическая панель для тестов ступеней M1 (известный ответ). Только для тестов.

Общий фактор u_t (AR(1)) входит в ошибку каждой бумаги: ln y_{t⁺} = lf + u_{t⁺} + шум; ẽ на дате d = u_d + шум → x_d предсказывает ошибку следующей пары.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_panel(n_days: int = 700, n_tick: int = 14, seed: int = 0, ar: float = 0.7, sd_u: float = 0.25, sd_n: float = 0.2, signal: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=n_days + 1)
    u = np.zeros(n_days + 1)
    for k in range(1, n_days + 1):
        u[k] = ar * u[k - 1] + sd_u * rng.standard_normal()
    if not signal:
        u = np.zeros(n_days + 1)
    rows = []
    for i in range(n_tick):
        lf0 = -7.0 + 0.05 * i
        noise = sd_n * rng.standard_normal(n_days)
        for k in range(n_days):
            rows.append((days[k], f"T{i:02d}", days[k + 1], float(np.exp(lf0 + u[k + 1] + noise[k])), lf0))
    fr = pd.DataFrame(rows, columns=["date", "ticker", "tp", "y", "lf"])
    return fr.sort_values(["date", "ticker"]).reset_index(drop=True)


def to_h5(fr1: pd.DataFrame) -> pd.DataFrame:
    """Кадр h5 из панели h1: цель — день t + 5 (y и t⁺ строки date + 4 сессии)."""
    g = fr1.groupby("ticker", sort=False)
    return fr1.assign(y=g["y"].shift(-4), tp=g["tp"].shift(-4)).dropna().reset_index(drop=True)


def qlike(y: np.ndarray, lf: np.ndarray) -> float:
    r = y / np.exp(lf)
    return float(np.mean(r - np.log(r) - 1.0))
