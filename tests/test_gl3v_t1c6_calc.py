"""T1 цикл 6: множитель режима — известный ответ и аналитический контроль (c = среднее y/F минимизирует QLIKE на закрытом пуле)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t1c6 import c6_calc as C

A = {0: 0.7, 1: 1.0, 2: 1.4}  # истинный множитель y/F по терцилю режима


def make(n: int = 700, tick: int = 4, seed: int = 1, effect: bool = True) -> tuple:
    """(кадр date, ticker, rv, f, tp; ряд режима z). y/F = A[терциль z на дате отсчёта] · шум; z — медленные блоки."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n)
    z = pd.Series(np.sin(np.arange(n) / 40.0) + 0.3 * np.sin(np.arange(n) / 7.0), index=dates)
    g = np.digitize(z.to_numpy(), np.quantile(z.to_numpy(), [1 / 3, 2 / 3]), right=True)
    rows = []
    for t in range(tick):
        f = np.exp(rng.normal(0, 0.3, n))
        ratio = np.array([A[k] for k in g]) if effect else np.ones(n)
        y = f * ratio * np.exp(rng.normal(0, 0.1, n))
        rows.append(pd.DataFrame({"date": dates, "ticker": f"T{t}", "rv": y, "f": f, "tp": list(dates[22:]) + [pd.NaT] * 22}))
    df = pd.concat(rows, ignore_index=True)
    return df[df["tp"].notna()].reset_index(drop=True), z


def test_analytic_control_mean_ratio_minimises_qlike():
    df, _ = make()
    q = (df["rv"] / df["f"]).to_numpy()
    grid = np.linspace(0.5, 1.6, 2201)
    loss = [float(np.mean(evalq.qlike(df["rv"].to_numpy(), c * df["f"].to_numpy()))) for c in grid]
    assert abs(grid[int(np.argmin(loss))] - q.mean()) < 1e-3


def test_one_group_equals_common_c_and_kal_kl3():
    df, z = make()
    one = C.factor(df, z, 1)
    assert np.allclose(one, C.common_c(df), rtol=0, atol=1e-12)
    assert np.allclose(C.common_c(df), pit.factor(df, "KL3"), rtol=0, atol=1e-12)


def test_group_factor_recovers_true_multiplier_by_tercile():
    df, z = make(n=1200)
    c = C.factor(df, z, 3)
    late = df["date"] >= df["date"].iloc[0] + pd.Timedelta(days=1300)
    zq = z.reindex(df["date"]).to_numpy()
    g = np.digitize(zq, np.quantile(z.to_numpy(), [1 / 3, 2 / 3]), right=True)
    for k, a in A.items():
        m = late.to_numpy() & (g == k)
        assert m.sum() > 100 and abs(float(np.mean(c[m])) - a) < 0.06


def test_fewer_than_min_pairs_gives_one_and_nan_regime_gives_one():
    df, z = make(n=120, tick=1)
    assert (C.factor(df, z, 3) == 1.0).all()  # закрытых пар < 60 в любой группе
    df, z = make()
    zn = z.copy()
    zn.iloc[:100] = np.nan
    assert (C.factor(df, zn, 3)[df["date"].isin(zn.index[:100]).to_numpy()] == 1.0).all()


def test_regime_is_trailing_window_and_nan_before_full_window():
    mrv = pd.Series(np.arange(1.0, 101.0), index=pd.bdate_range("2017-01-02", periods=100))
    z = C.regime(mrv, 22)
    assert z.iloc[:21].isna().all() and abs(z.iloc[21] - np.log(np.mean(np.arange(1.0, 23.0)))) < 1e-12


def test_market_mrv_known_answer_ignores_nonpositive():
    p = pd.DataFrame({"date": pd.to_datetime(["2017-01-02"] * 3 + ["2017-01-03"] * 2), "ticker": list("ABC") + list("AB"),
                      "rv": [1.0, 3.0, 0.0, np.nan, 2.0]})
    m = C.market_mrv(p)
    assert m.iloc[0] == 2.0 and m.iloc[1] == 2.0
