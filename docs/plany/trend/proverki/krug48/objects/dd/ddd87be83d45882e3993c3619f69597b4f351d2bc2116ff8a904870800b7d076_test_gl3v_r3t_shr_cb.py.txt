"""Р3-TST3: t3c4.shr (PIT, закрыто + 1, границы b, известный ответ) и t1c3b.cb_feat (сдвиг блока ln C)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_r3t_helpers import mutant
from models_v2.gl3v.t3c4 import shr
from models_v2.gl3v.t1c3b import cb_feat

SHR = "models_v2/gl3v/t3c4/shr.py"


def panel(n=300, slope=0.5, tick=tuple(f"T{i}" for i in range(17)), seed=3, lag=22):  # 17 бумаг: при трёх MIN_PAIRS = 1020 не набрать — тест вакуумный
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", periods=n)
    rows = []
    for t in tick:
        for i, x in enumerate(d):
            lf = rng.normal(0, 1)
            rows.append((x, t, float(np.exp(slope * lf)), float(np.exp(lf)), d[min(i + lag, n - 1)]))
    return pd.DataFrame(rows, columns=["date", "ticker", "rv", "f", "tp"])


def test_known_answer_params_slope_and_level():
    """Точная линия ln RV = 0,5·ln F → b = 0,5; c = mean(RV/g) считается по закрытым парам."""
    rng = np.random.default_rng(0)
    n_t, n = 17, 80
    tk = np.repeat(np.arange(n_t), n)
    x = rng.normal(0, 1, n_t * n)
    z = 0.5 * x
    ok, m, b, c = shr.params(x, z, np.exp(z), tk, n_t)
    assert ok.all() and np.isclose(b, 0.5)
    g = np.exp(m[tk] + 0.5 * (x - m[tk]))
    assert np.isclose(c, np.mean(np.exp(z) / g))


def test_b_clipped_to_lo_and_one_only_shrinks():
    rng = np.random.default_rng(1)
    n_t, n = 17, 80
    tk = np.repeat(np.arange(n_t), n)
    x = rng.normal(0, 1, n_t * n)
    assert shr.params(x, 3.0 * x, np.exp(3.0 * x), tk, n_t)[2] == 1.0  # растяжение запрещено
    assert shr.params(x, 0.01 * x, np.exp(0.01 * x), tk, n_t)[2] == shr.B_LO


def test_too_few_pairs_gives_identity():
    p = panel(n=40)  # 40 закрытых пар максимум < MIN_T у каждой бумаги
    out = shr.shrink(p)
    assert np.allclose(out["f"], p.sort_values(["date", "ticker"])["f"].to_numpy())


def test_future_pair_does_not_change_past_forecast():
    p = panel()
    q = p.copy()
    last = p["date"].max() - pd.Timedelta(days=60)
    q.loc[q["date"] > last, "rv"] *= 100.0
    a, b = shr.shrink(p), shr.shrink(q)
    assert (a["b"] < 1).any(), "тест вакуумный: сжатие не включилось"
    old = a["date"] <= last
    assert np.array_equal(a.loc[old, "f"].to_numpy(), b.loc[old, "f"].to_numpy())


def test_closed_plus_one_mutants_caught():
    """Пара с t⁺ = d закрыта, t⁺ = d + 1 — нет; мутант «все пары» меняет прошлое."""
    m = mutant(SHR, "all_pairs", "cl = order[:pos]", "cl = order")
    p = panel()
    q = p.copy()
    last = p["date"].max() - pd.Timedelta(days=60)
    q.loc[q["date"] > last, "rv"] *= 100.0
    old = p.sort_values(["date", "ticker"])["date"].reset_index(drop=True) <= last
    a, b = m.shrink(p), m.shrink(q)
    assert not np.array_equal(a.loc[old, "f"].to_numpy(), b.loc[old, "f"].to_numpy()), "мутант не пойман"
    m2 = mutant(SHR, "left", 'side="right"', 'side="left"')
    p2 = panel(lag=1)  # t⁺ = d + 1 сессия
    d_mid = p2["date"].unique()[200]
    base = shr.shrink(p2)
    alt = p2.copy()
    alt.loc[(alt["tp"] == d_mid), "rv"] *= 50.0  # пары, закрывающиеся ровно в день d_mid
    sel = lambda df: df[df["date"] == d_mid]["f"].to_numpy()
    assert not np.array_equal(sel(shr.shrink(alt)), sel(base))  # t⁺ = d учтена
    assert np.array_equal(sel(m2.shrink(alt)), sel(m2.shrink(p2)))  # мутант её не видит


# ---------- t1c3b.cb_feat ----------

def test_shift_block_known_answer_and_nonvalid_untouched():
    X = np.arange(12, dtype=float).reshape(6, 2)
    ok = np.array([1, 1, 0, 1, 1, 1], bool)
    tk = np.array(["A"] * 6)
    out = cb_feat.shift_block(X, ok, tk, {"A": 1})
    iv = np.where(ok)[0]
    assert np.array_equal(out[iv], X[iv][(np.arange(5) - 1) % 5])
    assert np.array_equal(out[2], X[2])
    assert cb_feat.check_shift(X, out, ok, tk) == []


def test_shift_block_never_crosses_tickers():
    X = np.arange(16, dtype=float).reshape(8, 2)
    ok = np.ones(8, bool)
    tk = np.array(list("AAAABBBB"))
    out = cb_feat.shift_block(X, ok, tk, {"A": 1, "B": 2})
    assert set(out[:4, 0]) == set(X[:4, 0]) and set(out[4:, 0]) == set(X[4:, 0])


def test_check_shift_catches_mutants():
    X = np.arange(20, dtype=float).reshape(10, 2)
    ok = np.ones(10, bool)
    tk = np.array(list("AAAAABBBBB"))
    good = cb_feat.shift_block(X, ok, tk, {"A": 2, "B": 3})
    assert cb_feat.check_shift(X, good, ok, tk) == []
    cross = X.copy()
    cross[[0, 9]] = X[[9, 0]]  # значение ушло в другую бумагу
    assert cb_feat.check_shift(X, cross, ok, tk)
    half = good.copy()
    half[:, 1] = X[:, 1]  # сдвинут только один столбец блока
    assert cb_feat.check_shift(X, half, ok, tk)
    assert cb_feat.check_shift(X, X.copy(), ok, tk)  # тождественный сдвиг
    nov = good.copy()
    ok2 = ok.copy()
    ok2[3] = False
    assert cb_feat.check_shift(X, nov, ok2, tk)  # тронута непригодная строка


def test_mutant_np_roll_over_all_rows_caught_by_nonvalid_check():
    m = mutant("models_v2/gl3v/t1c3b/cb_feat.py", "roll_all",
               "ix = np.where((tickers == t) & ok)[0]\n        n = len(ix)\n        out[ix] = X[ix][(np.arange(n) - lag) % n]",
               "ix = np.where(tickers == t)[0]\n        n = len(ix)\n        out[ix] = X[ix][(np.arange(n) - lag) % n]")
    X = np.arange(12, dtype=float).reshape(6, 2)
    ok = np.array([1, 1, 0, 1, 1, 1], bool)
    tk = np.array(["A"] * 6)
    assert cb_feat.check_shift(X, cb_feat.shift_block(X, ok, tk, {"A": 1}), ok, tk) == []
    assert m.check_shift(X, m.shift_block(X, ok, tk, {"A": 1}), ok, tk), "сдвиг по всем строкам не пойман"
