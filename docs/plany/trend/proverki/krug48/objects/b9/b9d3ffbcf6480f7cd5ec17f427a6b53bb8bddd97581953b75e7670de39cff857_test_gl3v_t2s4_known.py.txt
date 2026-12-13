"""T2S4: известный ответ — при одном входе прогноз есть функция rv_m0; форма прогноза (диагностика) на заданной функции; число листьев пней."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t2s4 import calc, diag


def _synth(n: int = 3000):
    rng = np.random.default_rng(1)
    dates = np.sort(rng.choice(pd.date_range("2013-01-01", "2020-12-20").values, n))
    return dates, np.exp(rng.normal(-1, 0.5, n))


def test_shape_known_answer_power_function():
    """F = 2·m0^0,5: наклон ln F по ln m0 = 0,5, Spearman 1, убывающих шагов нет, R² = 1, значений F столько же, сколько m0, одно F на одно m0."""
    _, m0 = _synth()
    g = pd.DataFrame({"m0": m0, "F": 2.0 * m0 ** 0.5})
    s = diag.shape_of(g)
    assert abs(s["slope"] - 0.5) < 1e-9 and abs(s["spearman"] - 1) < 1e-12 and s["decreasing"] == 0 and abs(s["r2"] - 1) < 1e-9
    assert s["max_F_per_m0"] == 1 and s["distinct"] == len(np.unique(np.round(np.log(g["F"]), 12)))


def test_shape_known_answer_detects_decreasing_steps_and_non_function():
    """Мутанты: убывающая функция даёт долю убывающих шагов ≈ 1 и Spearman −1; два разных F на одно m0 — max_F_per_m0 = 2."""
    _, m0 = _synth(500)
    s = diag.shape_of(pd.DataFrame({"m0": m0, "F": 1.0 / m0}))
    assert s["decreasing"] > 0.99 and s["spearman"] < -0.999
    g = pd.DataFrame({"m0": np.repeat(m0[:50], 2), "F": np.tile([1.0, 2.0], 50) * np.repeat(m0[:50], 2)})
    assert diag.shape_of(g)["max_F_per_m0"] == 2


def _ctx():
    from models_v2.gl3v.common import data
    from models_v2.gl3v.t2 import ctx as C
    rng = np.random.default_rng(0)
    dates = np.concatenate([pd.date_range(f"{y}-01-02", f"{y}-12-20", periods=100).values for y in range(2013, 2026)])
    n = len(dates) * 3
    cx = C.Ctx.__new__(C.Ctx)
    cx.date, cx.ticker = np.tile(dates, 3).astype("datetime64[ns]"), np.repeat(np.array(["A", "B", "C"]), len(dates))
    cx.tp, cx.cols = cx.date + np.timedelta64(5, "D"), list(data.HARJ_D0)
    cx.year = pd.DatetimeIndex(cx.date).year.to_numpy()
    cx.X = np.exp(rng.normal(-1, 0.5, size=(n, 8))).astype(np.float32)
    cx.X[:, cx.cols.index("rv_m0")] = np.exp(-1 + 0.25 * rng.integers(-4, 5, n)).astype(np.float32)  # 9 различных значений rv_m0
    cx.y = np.exp(0.7 * np.log(cx.X[:, 0]) + 0.3 * np.log(cx.X[:, cx.cols.index("rv_m0")]) + 0.05 * rng.normal(size=n))
    cx.yc, cx.m0, cx.n, cx.h = cx.y.copy(), cx.X[:, cx.cols.index("rv_m0")].astype(float), n, 22
    return cx


def test_forecast_with_one_input_is_function_of_that_input_and_mutation_eight_inputs_is_not(monkeypatch):
    """Прогноз модели на одном входе: на каждом шаге строки с равным rv_m0 получают одно F; мутант «вернулись 8 входов» это нарушает."""
    monkeypatch.setattr(calc, "hp_of", lambda c: {"max_depth": c.depth, "learning_rate": 0.2, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1})
    cx = _ctx()
    for cols, want in (("F1", 1), ("ALL", None)):
        df = calc.series(cx, calc.Cfg(22, cols, 3, 20, None, 1, (42,)), 42, (2021, 2022))[0]
        mx = int(df.groupby(["step", "rv_m0"])["F"].nunique().max())
        assert mx == 1 if want == 1 else mx > 1


def test_leaves_known_answer_on_stumps():
    """Пни (глубина 1) дают ровно два листа на дерево; мутация «считать узлы» дала бы три."""
    import xgboost as xgb
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 1))
    m = xgb.XGBRegressor(n_estimators=7, max_depth=1, learning_rate=0.3, tree_method="hist", n_jobs=1).fit(X, X[:, 0] ** 2 + 0.1 * rng.normal(size=500))
    assert calc.leaves(m, 7) == 14 and calc.leaves(m, 3) == 6
