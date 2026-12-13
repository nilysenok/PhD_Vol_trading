"""T3, цикл 8: известные ответы и причинность механизмов (слой KL1, сглаживание, долгая память, цель QLIKE, веса) с мутациями."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c8 import layers as lay
from models_v2.gl3v.t3c8 import train


def _frame(n=400, tick="A", amp=0.5, lag=22):
    """Бумага с ln(RV/F) = ±amp поочерёдно (дисперсия известна), t⁺ = дата + lag торговых строк."""
    d = pd.bdate_range("2017-01-02", periods=n + lag)
    e = amp * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    return pd.DataFrame({"date": d[:n], "ticker": tick, "rv": np.exp(e), "f": 1.0, "tp": d[lag:n + lag]})


def test_level_layer_known_answer_units_and_first_pairs():
    fr = _frame()
    out = lay.level_layer(fr)
    # дисперсия ±0,5 при n закрытых парах: Σe² = n·0,25, Σe ∈ {0, ±0,5}; к концу ряда c → exp(0,25/2)
    assert abs(out["f"].iloc[-1] - np.exp(0.25 / 2)) < 2e-3
    assert (out["f"].iloc[:20] == 1.0).all()  # меньше 60 закрытых пар — множитель 1
    assert not np.isclose(out["f"].iloc[-1], 0.25 / 2) and not np.isclose(out["f"].iloc[-1], np.exp(0.25))  # мутации «нет exp» и «нет деления на 2»


def test_level_layer_uses_only_pairs_closed_by_date_and_mutation_future_pool_is_caught():
    fr = _frame()
    base = lay.level_layer(fr)["f"].to_numpy()
    d = 250
    bad = fr.copy()
    bad.loc[bad["tp"] > fr["date"].iloc[d], "rv"] *= 50.0  # меняем факты пар, закрытых после даты d
    assert np.allclose(lay.level_layer(bad)["f"].to_numpy()[: d + 1], base[: d + 1])
    leak = lambda df: lay.level_layer(df.assign(tp=df["tp"] - pd.Timedelta(days=60)))["f"].to_numpy()  # noqa: E731  мутация «пул видит будущее»
    assert not np.allclose(leak(bad)[: d + 1], leak(fr)[: d + 1])


def test_smooth_known_answer_causality_per_ticker_and_order():
    d = pd.bdate_range("2020-01-01", periods=40)
    f = np.r_[np.ones(10), np.full(30, np.e)]
    fr = pd.concat([pd.DataFrame({"date": d, "ticker": "A", "rv": 1.0, "f": f}), pd.DataFrame({"date": d, "ticker": "B", "rv": 1.0, "f": 2.0})], ignore_index=True)
    s = lay.smooth_lnf(fr, hl=5)
    a = np.log(s[s.ticker == "A"]["f"].to_numpy())
    assert np.allclose(a[:10], 0.0) and abs(a[14] - (1 - 0.5 ** (5 / 5))) < 1e-12  # пятая строка после скачка — половина (полураспад 5)
    assert np.allclose(s[s.ticker == "B"]["f"], 2.0)  # бумага B не зависит от A
    assert (s.index == fr.index).all() and (s["ticker"] == fr["ticker"]).all()
    fut = fr.copy()
    fut.loc[(fut.ticker == "A") & (fut.index == 30), "f"] = 99.0  # будущее значение не меняет прошлое
    assert np.allclose(lay.smooth_lnf(fut, hl=5)["f"].to_numpy()[:30], s["f"].to_numpy()[:30])


def test_memory_features_known_answer_pit_and_mutation_window_with_day_t():
    n = 300
    pr = pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=n), "ticker": "A", "rv": np.arange(1, n + 1, dtype=float)})
    M = lay.memory_features(pr)
    t = 200
    v = np.arange(1, n + 1, dtype=float)
    assert np.isclose(M[t, 0], v[t - 126:t].mean()) and M[t, 1] == v[t - 1] and M[t, 2] == M[t, 1]  # окно t−126…t−1
    assert np.isnan(M[:lay.MEM_MIN]).all() and np.isfinite(M[lay.MEM_MIN + 1]).all()
    pr2 = pr.copy()
    pr2.loc[t:, "rv"] = 1e6  # день t и позже не входят в признак строки t
    assert np.array_equal(lay.memory_features(pr2)[: t + 1], M[: t + 1], equal_nan=True)
    mut = pr.groupby("ticker")["rv"].transform(lambda s: s.rolling(126, min_periods=22).mean()).to_numpy()  # мутация: окно с днём t
    assert mut[t] != M[t, 0]


def test_qlike_objective_known_answer_and_clip():
    g, h = lay.qlike_objective()(np.array([0.0, np.log(2.0), 100.0, -100.0]), np.zeros(4))
    assert np.allclose(g[:2], [0.0, -1.0]) and np.allclose(h[:2], [1.0, 2.0])
    assert np.isclose(h[2], np.exp(8.0)) and np.isclose(h[3], np.exp(-8.0))


def test_qo_learns_arithmetic_mean_level_not_geometric():
    """y ~ LogN(0, 1): оптимум QLIKE ln F = 0,5 (ln среднего), L2 по ln даёт 0 (среднее ln). Мутации: нет стартовой оценки, знак градиента — не сходятся к 0,5."""
    rng = np.random.default_rng(1)
    n = 1500
    d = pd.bdate_range("2014-01-01", periods=n)
    pr = pd.DataFrame({"date": d, "tp": d + pd.Timedelta(days=1), "ticker": "X", "y": np.exp(rng.normal(0.0, 1.0, n))})
    X, y = rng.normal(size=(n, 3)), np.log(pr["y"].to_numpy())
    spec = eng.mk(split="P", esy=1, ntrees=[80], hp={"num_leaves": 2, "min_child_samples": 50, "learning_rate": 0.2, "subsample": 1.0, "subsample_freq": 0,
                                                    "colsample_bytree": 1.0, "n_estimators": 80})
    Y = int(pr["date"].dt.year.max())
    te = train.fit_qo(pr, X, y, Y, spec, 7)["test"]
    ln_f = float(np.log(te["f"]).mean())
    assert abs(ln_f - 0.5) < 0.2, ln_f
    l2 = lgb.LGBMRegressor(n_estimators=80, num_leaves=2, learning_rate=0.2, verbose=-1).fit(X[:1000], y[:1000]).predict(X[1000:])
    assert abs(float(l2.mean())) < 0.2 and ln_f - float(l2.mean()) > 0.3  # тот же вход, L2 по ln — геометрический уровень


def test_age_weights_known_answer_and_only_the_past():
    d = pd.Series(pd.Timestamp("2020-01-01") - pd.to_timedelta([0, 1095, 2190], unit="D")).sort_values(ignore_index=True, ascending=False)
    assert np.allclose(lay.age_weights(d, lay.AGE_HALF_H1), [1.0, 0.5, 0.25])
    dates = pd.Series(pd.bdate_range("2015-01-01", periods=300))
    w = lay.age_weights(dates, 1095)
    assert (np.diff(w) >= 0).all() and w[-1] == 1.0  # мутация «возраст от будущего / первой даты» убывает к концу
