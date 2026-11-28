"""Помощники тестов T1 цикла 9: синтетическая панель (AR(1) в ln RV, 3 бумаги, рабочие дни с 2014), возмущение данных с года, ручная модель h1. Реальные данные здесь не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import feat

JC = ("jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22")


def synth(n: int = 2200, seed: int = 1, rho: float = 0.8, tickers=("A", "B", "C")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + 0.3 * rng.standard_normal()
        d = pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(x - 6 + 0.2 * k)})
        for c in JC:
            d[c] = np.exp(rng.normal(-9, 1, n))
        parts.append(d)
    return data._add_targets(pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True))


def perturbed(p: pd.DataFrame, from_year: int) -> pd.DataFrame:
    """Панель с данными (RV и скачки) с года `from_year`, умноженными на 3 и на 5; цели пересчитаны."""
    q = p[["date", "ticker", "rv", *JC]].copy()
    m = q["date"].dt.year >= from_year
    q.loc[m, "rv"] *= 3.0
    q.loc[m, list(JC)] *= 5.0
    return data._add_targets(q)


def equal_until(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    k = lambda d: d[d["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy()  # noqa: E731
    return len(k(a)) == len(k(b)) > 0 and bool(np.array_equal(k(a), k(b)))


def hand_model(tickers, b=(0.5, 0.2, 0.1), jump=(0.0,) * 5, icpt=0.3) -> dict:
    """Модель h1 «fe» с заданными коэффициентами: ln RV_d, ln RV_w, ln RV_m, 5 скачков; свободный член общий."""
    c = np.array([*b, *jump], dtype=float)
    return {"het": "fe", "pool": (c, icpt), "t": {t: (c, icpt) for t in tickers}}


def lgv(x) -> np.ndarray:
    return feat.lg(np.asarray(x, dtype=float))
