"""Р5-C5H22: синтетический мир для тестов ступеней h = 22 (только для тестов; данных проекта не читает).

ln y строки (d, бумага i), цель на t⁺ = d + H сессий: μ_i + dyn·S_{i,t⁺} + mamp·M_{t⁺} + 0.3·ε (S — AR(1) бумаги, M — AR(1) рынка с ρ = mrho).
Входной ln F⁰: μ_i + dyn·S_{i,t⁺} + nz·шум (рынок в нём отсутствует; шум не связан с y). dyn = 0 — «динамика ≡ шум»; nz = 0, dyn > 0 — «динамика информативна».
drift — медленный скачкообразный уровень бумаги (раз в 220 сессий), входит и в цель, и в F⁰ (уровень бумаги отдельно от динамики).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

H = 22


def world(n_days: int = 700, n_t: int = 17, seed: int = 0, dyn: float = 0.0, nz: float = 0.5, mamp: float = 0.0,
          mrho: float = 0.97, drift: float = 0.0) -> tuple:
    """-> (кадр date, ticker, y, tp; ln F⁰ по строкам). Кадр по дате, затем по бумаге; RangeIndex."""
    rng = np.random.default_rng(seed)
    n = n_days + H
    dates = pd.bdate_range("2018-01-01", periods=n)
    mu = np.linspace(-0.8, 0.8, n_t)
    S = np.zeros((n_t, n))
    for t in range(1, n):
        S[:, t] = 0.5 * S[:, t - 1] + rng.normal(size=n_t) * np.sqrt(0.75)
    M = np.zeros(n)
    for t in range(1, n):
        M[t] = mrho * M[t - 1] + rng.normal() * np.sqrt(max(1.0 - mrho ** 2, 1e-12)) * 0.5
    lvl = drift * np.cumsum(rng.normal(size=(n_t, n // 220 + 1)), axis=1)[:, np.arange(n) // 220]
    rows = []
    for k in range(n_days):
        for i in range(n_t):
            t = k + H
            sig = mu[i] + lvl[i, t] + dyn * S[i, t]
            lny = sig + mamp * M[t] + 0.3 * rng.normal() - 0.045
            rows.append((dates[k], f"T{i:02d}", float(np.exp(lny)), dates[t], sig + nz * rng.normal()))
    df = pd.DataFrame(rows, columns=["date", "ticker", "y", "tp", "lf"])
    return df.drop(columns="lf"), df["lf"].to_numpy(float)


def monthly_steps(fr: pd.DataFrame, closed_only: bool = True) -> list:
    """Месячные шаги: тест — строки месяца даты; обучение — t⁺ < начала месяца (closed_only) или все строки с датой < начала (проверка защиты)."""
    out, per = [], fr["date"].dt.to_period("M")
    for m in sorted(per.unique()):
        te = np.flatnonzero((per == m).to_numpy())
        start = fr["date"].iloc[te].min()
        key = fr["tp"] if closed_only else fr["date"]
        out.append(SimpleNamespace(start=start, test=te, train=np.flatnonzero((key < start).to_numpy())))
    return out
