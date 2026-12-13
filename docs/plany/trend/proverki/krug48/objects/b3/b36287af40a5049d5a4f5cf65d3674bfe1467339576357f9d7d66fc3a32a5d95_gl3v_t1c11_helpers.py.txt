"""Помощники тестов T1 цикла 11: синтетическая панель (из помощников цикла 10), возмущение данных с года, мутант функции по исходному тексту, синтетический кадр L1.
Реальные данные здесь не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tests.gl3v_t1c10_helpers import mutant, perturbed, synth  # noqa: F401  (реэкспорт: свои помощники цикла 11 строятся на них)

N_DEV = 2000  # рабочих дней с 2014-01-01 — до сентября 2021: панель укладывается в dev
T17 = tuple(f"T{i:02d}" for i in range(17))


def panel(tickers=("A", "B", "C"), seed: int = 1) -> pd.DataFrame:
    return synth(n=N_DEV, seed=seed, tickers=tickers)


def panel_dev17(seed: int = 5) -> pd.DataFrame:
    """17 бумаг, даты до 31.12.2021 включительно, цели пересчитаны (панель dev целиком: все годы 2017–2021 заполнены)."""
    p = synth(n=2200, seed=seed, tickers=T17)
    cols = [c for c in p.columns if c in ("date", "ticker", "rv", "rsv_pos", "rsv_neg", "rkurt", "jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22")]
    from models_v2.gl3v.common import data
    return data._add_targets(p[p["date"] <= pd.Timestamp("2021-12-31")][cols].reset_index(drop=True))


def equal_until(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    """Ряды (date, ticker, f) равны побитно до года включительно."""
    k = lambda d: np.log(d[d["date"].dt.year <= last_year].sort_values(["ticker", "date"])["f"].to_numpy())  # noqa: E731
    return len(k(a)) == len(k(b)) > 0 and bool(np.array_equal(k(a), k(b)))


def ratio_frame(n: int = 400, ratio: float = 2.0, tickers=("A", "B", "C"), lag: int = 22, spike_at: int | None = None, spike: float = 1e6) -> pd.DataFrame:
    """Кадр date, ticker, rv, f, tp: F = 1, y = ratio (постоянное отношение), t⁺ — дата через `lag` сессий; spike_at — номер даты, у которой y = spike (по всем бумагам)."""
    d = pd.bdate_range("2020-01-01", periods=n + lag)
    rows = []
    for t in tickers:
        for i in range(n):
            rows.append({"date": d[i], "ticker": t, "rv": spike if spike_at == i else ratio, "f": 1.0, "tp": d[i + lag]})
    return pd.DataFrame(rows)
