"""Р5-C6H22: синтетические входы для тестов ступеней ZY, SB (только для тестов; данных проекта не читает).

Миры — `t4c5.h22_syn.world` (ln y = μ_i + dyn·S + 0,3·ε, ln F⁰ = сигнал + шум). Здесь — рыночный сдвиг уровня: ln y всех бумаг +δ в сессиях цели [i0, i0 + width) календаря кадра.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import h22_syn as W6

world, monthly_steps = W6.world, W6.monthly_steps


def alt_world(n_days: int = 1100, n_t: int = 17, seed: int = 0, idio: float = 0.05, nz: float = 0.3) -> tuple:
    """Мир без случайных рыночных дрейфов: ln y = μ_i + 0,3·(±1 через день t⁺) + idio·ε − 0,045, ln F⁰ = μ_i + nz·ε. Рыночный ряд m_t чередуется, шума почти нет —
    ложных тревог нет, сдвиг уровня (`with_shift`) — единственное событие. Формат — как у `world`."""
    rng, H = np.random.default_rng(seed), W6.H
    dates = pd.bdate_range("2018-01-01", periods=n_days + H)
    mu = np.linspace(-0.8, 0.8, n_t)
    alt = np.where(np.arange(n_days) % 2 == 0, 1.0, -1.0)
    lny = mu[None, :] + 0.3 * alt[:, None] + idio * rng.normal(size=(n_days, n_t)) - 0.045
    lf = mu[None, :] + nz * rng.normal(size=(n_days, n_t))
    fr = pd.DataFrame({"date": np.repeat(dates[:n_days].to_numpy(), n_t), "ticker": np.tile([f"T{i:02d}" for i in range(n_t)], n_days),
                       "y": np.exp(lny).ravel(), "tp": np.repeat(dates[H:].to_numpy(), n_t)})
    return fr, lf.ravel()


def tp_calendar(fr: pd.DataFrame) -> np.ndarray:
    return np.sort(fr["tp"].unique())


def with_shift(fr: pd.DataFrame, i0: int, delta: float, width: int = 10 ** 9) -> pd.DataFrame:
    """Копия кадра: y × e^δ там, где t⁺ — сессия номер [i0, i0 + width) среди различных t⁺ кадра."""
    cal = tp_calendar(fr)
    ix = np.searchsorted(cal, fr["tp"].to_numpy())
    out = fr.copy()
    out["y"] = np.where((ix >= i0) & (ix < i0 + width), fr["y"].to_numpy(float) * np.exp(delta), fr["y"].to_numpy(float))
    return out
