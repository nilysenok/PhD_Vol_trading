"""Р5-GRU: мутант «будущее окно в смещении» и PIT-проверка смещения/множителя на синтетике (проверка должна падать на мутанте)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gru22 import decomp as D
from models_v2.gl3v.gru22 import load

H = 22


def frame(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Две бумаги, торговые дни подряд; t⁺ = дата через 22 сессии; ошибка e дрейфует, чтобы будущее отличалось от прошлого."""
    days = pd.bdate_range("2017-01-02", periods=n + H)
    rows = []
    for t, shift in (("A", 0.0), ("B", 0.4)):
        rng = np.random.default_rng(seed + len(t) + int(shift * 10))
        e = shift + np.cumsum(rng.normal(scale=0.05, size=n)) + rng.normal(scale=0.3, size=n)
        f = np.exp(rng.normal(size=n))
        rows.append(pd.DataFrame({"date": days[:n], "ticker": t, "tp": days[H:H + n], "y": f * np.exp(e), "f": f}))
    return pd.concat(rows, ignore_index=True)


def pit_gap(fn, df: pd.DataFrame, step: int = 40) -> float:
    """Макс. расхождение значения дня d на полном кадре и на кадре, усечённом до пар t⁺ ≤ d (строки даты d — запрос)."""
    worst = 0.0
    for d in np.sort(df["date"].unique())[100::step]:
        cut = df[(df["tp"] <= d) | (df["date"] == d)].reset_index(drop=True)
        a = fn(cut)[(cut["date"] == d).to_numpy()]
        b = fn(df)[(df["date"] == d).to_numpy()]
        worst = max(worst, float(np.nanmax(np.abs(a - b))))
    return worst


def test_pit_bias_honest_is_pit_and_known_answer():
    df = frame()
    assert pit_gap(lambda x: D.pit_bias(x, 252), df) == 0.0
    c = df.assign(y=df["f"] * np.exp(0.3))
    b = D.pit_bias(c, 252)
    assert np.isnan(b[:D.MIN_CLOSED + H - 1]).all() or np.isnan(b[0])
    assert np.allclose(b[~np.isnan(b)], 0.3, atol=1e-12) and (~np.isnan(b)).sum() > 0


def test_mutant_future_window_in_bias_is_caught():
    df = frame()
    assert pit_gap(lambda x: D.pit_bias(x, 252, lead_days=31), df) > 1e-3


def test_mutant_kl1_pool_with_future_is_caught_and_honest_is_exact():
    df = frame(seed=5)
    assert pit_gap(lambda x: load.kl1(x, "GRU"), df) == 0.0
    assert pit_gap(lambda x: load.kl1(x, "GRU", lead_days=31), df) > 1e-6


def test_kl1_known_answer_constant_error_variance_zero():
    """e ≡ const → дисперсия e равна 0, КЛ1 = 1 (множитель exp(var/2))."""
    df = frame()
    df = df.assign(y=df["f"] * np.exp(0.4))
    c = load.kl1(df, "GRU")
    assert np.allclose(c, 1.0, atol=1e-12)


def test_kl1_known_answer_two_point_variance():
    """Пул закрытых пар: e = ±s поровну → var = s²·n/(n−1); c = exp(var/2) для дат после закрытия всех пар."""
    n = 400
    days = pd.bdate_range("2017-01-02", periods=n + H)
    s = 0.5
    e = np.where(np.arange(n) % 2 == 0, s, -s)
    df = pd.DataFrame({"date": days[:n], "ticker": "A", "tp": days[H:H + n], "y": np.exp(e), "f": 1.0})
    c = load.kl1(df, "GRU")
    k = np.searchsorted(days[H:H + n], days[n - 1], side="right")  # закрытые пары последней даты
    ee = e[:k]
    var = (np.sum(ee ** 2) - np.sum(ee) ** 2 / k) / (k - 1)
    assert c[-1] == np.exp(var / 2)
