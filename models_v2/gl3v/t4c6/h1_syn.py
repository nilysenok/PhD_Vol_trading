"""Р5-C6H1: синтетика для тестов N1, G2 (известный ответ). Только для тестов; реальные данные не читает.

`make_bars` — 10-минутные бары с ночными разрывами и вечерними барами; `make_panel` — кадр пар h1 и склад признаков,
где ln y_{t⁺} = lf + β·q_d + шум (признак d предсказывает ошибку пары d → t⁺).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAIN_MIN = [600 + 10 * k for k in range(53)]  # 10:00 … 18:40


def make_bars(n_days: int = 120, seed: int = 0, gap_sd: float = 0.01, step_sd: float = 0.002, evening: bool = False,
              start: str = "2018-01-01") -> pd.DataFrame:
    """begin, open, high, low, close; первый бар дня открывается с разрывом gap_sd от прошлого закрытия."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days)
    rows, prev = [], 100.0
    for d in days:
        mins = MAIN_MIN + ([1145 + 10 * k for k in range(4)] if evening else [])
        for j, m in enumerate(mins):
            o = prev * float(np.exp(gap_sd * rng.standard_normal())) if j == 0 else prev
            sd = step_sd * (5.0 if m > 1140 else 1.0)
            c = o * float(np.exp(sd * rng.standard_normal()))
            hi, lo = max(o, c) * (1 + abs(sd * rng.standard_normal())), min(o, c) * (1 - abs(sd * rng.standard_normal()))
            rows.append((d + pd.Timedelta(minutes=m), o, hi, lo, c))
            prev = c
    return pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close"])


def make_panel(n_days: int = 700, n_tick: int = 6, seed: int = 0, beta: float = 0.3, sd_n: float = 0.2, signal: bool = True) -> tuple:
    """-> (fr: date, ticker, tp, y, lf; feat: ticker, date, q, xG); xG — независимый шум."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=n_days + 1)
    fr_rows, ft_rows = [], []
    for i in range(n_tick):
        q, xg = rng.standard_normal(n_days), rng.standard_normal(n_days)
        eps = sd_n * rng.standard_normal(n_days)
        lf0 = -7.0 + 0.05 * i
        for k in range(n_days):
            u = beta * q[k] if signal else 0.0
            fr_rows.append((days[k], f"T{i:02d}", days[k + 1], float(np.exp(lf0 + u + eps[k])), lf0))
            ft_rows.append((f"T{i:02d}", days[k], q[k], xg[k]))
    fr = pd.DataFrame(fr_rows, columns=["date", "ticker", "tp", "y", "lf"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    feat = pd.DataFrame(ft_rows, columns=["ticker", "date", "q", "xG"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    return fr, feat
