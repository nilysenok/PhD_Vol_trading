"""st25_k14: регрессия K14.W62 своим кодом — известные ответы на синтетике (МНК, фильтр, обратная степень, окна RV, лаги J, дефектные пары, границы обучения, ранний старт), пустая лента, дыры."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_synt as S

P = S.synthetic_panel()


def _p(rows: dict) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_power_and_back_are_inverse():
    x = np.array([1e-6, 3e-4, 0.5, 2.0])
    np.testing.assert_allclose(K.to_f(K.power(x)), x, rtol=1e-12)
    assert K.to_f(np.array([-5.0, 0.0]))[0] == K.EPS  # перепутанный знак: отрицательный ŷ → пол 1e-10, не комплексное число


def test_ols_recovers_exact_linear_and_predicts():
    rng = np.random.default_rng(1)
    X = rng.uniform(0.1, 2.0, (300, 9))
    b0 = np.arange(1.0, 11.0) / 10
    y = np.column_stack([X, np.ones(300)]) @ b0
    tr = np.arange(250)
    b, full = K.ols(X, y, tr)
    assert full
    np.testing.assert_allclose(b, b0, atol=1e-8)
    z, bad = K.predict(X, b, np.arange(250, 300), (y[tr].min(), y[tr].max(), y[tr].mean()))
    # строки вне диапазона цели обучения заменены средним; остальные равны точному ответу
    np.testing.assert_allclose(z[~bad], y[250:][~bad], atol=1e-8)


def test_filter_bounds_and_sign():
    lo, hi, mean = 1.0, 2.0, 1.5
    X = np.zeros((5, 1))
    b = np.array([1.0, 0.0])
    for z0, repl in ((0.99, True), (1.0, False), (2.0, False), (2.49, False), (2.51, True)):  # верхняя граница 1,25 · max = 2,5
        z, bad = K.predict(np.full((1, 1), z0), b, np.array([0]), (lo, hi, mean))
        assert bool(bad[0]) is repl and (z[0] == (mean if repl else z0))
    z, bad = K.predict(np.full((1, 1), np.nan), b, np.array([0]), (lo, hi, mean))
    assert bad[0] and z[0] == mean  # не конечный → среднее
    z, bad = K.predict(np.full((1, 1), -3.0), b, np.array([0]), (lo, hi, mean))
    assert bad[0]  # перепутанный знак: отрицательный прогноз не проходит


def test_filter_stats_use_only_training_rows():
    yt = np.array([1.0, 2.0, 3.0, 100.0, -50.0])
    tr = np.array([0, 1, 2])
    assert K.filter_stats(yt, tr, np.arange(5)) == (1.0, 3.0, 2.0)


def test_rv_windows_ffill_and_windows():
    p = _p({"ticker": ["A"] * 30 + ["B"] * 30, "rv": np.r_[np.arange(1.0, 31.0), np.arange(101.0, 131.0)]})
    p.loc[10, "rv"] = 0.0  # дыра: нулевой RV → последнее положительное (10)
    w = K.rv_windows(p)
    assert w[10, 0] == 10.0 and np.isnan(w[:21, 2]).all() and np.isfinite(w[21:30, 2]).all()
    assert w[4, 1] == (1 + 2 + 3 + 4 + 5) / 5 and w[25, 1] == np.mean([22.0, 23, 24, 25, 26])
    assert np.isnan(w[30:34, 1]).all() and w[34, 1] == np.mean(np.arange(101.0, 106.0))  # бумага B не наследует окна A


def test_jump_lags_shift_within_ticker():
    p = _p({"ticker": ["A"] * 20 + ["B"] * 20, "jump": np.arange(40.0), "rv": 1.0})
    jc = K.j_components(p)
    assert list(jc.columns) == ["j0", "j5", "j6", "j8", "j10", "j12"]
    assert (jc["j0"] == p["jump"]).all() and jc.loc[7, "j5"] == 2.0 and jc.loc[19, "j12"] == 7.0
    assert jc.loc[20:24, "j5"].isna().all() and jc.loc[25, "j5"] == 20.0  # лаги не перетекают в следующую бумагу
    assert jc.loc[0:11, "j12"].isna().all()


def _defect_panel(ratio):
    n = 60
    close = np.full(n, 100.0)
    close[30:] *= ratio
    return _p({"ticker": "A", "close": close, "rv": 1.0, "jump": 0.0})


def test_defect_pairs_window_and_target_row():
    fl = K.defect_pairs(_defect_panel(6.0), 5)
    assert np.flatnonzero(fl).tolist() == [25] + list(range(30, 52))  # строка t + h = 30, и окно 22 строки с дефектного дня
    assert not K.defect_pairs(_defect_panel(4.9), 5).any()
    assert K.defect_pairs(_defect_panel(1 / 6.0), 1)[30:52].all()  # падение в 6 раз — тоже дефект


def test_train_masks_boundaries():
    d = pd.Timestamp(2018, 1, 1)
    dates = np.array(pd.to_datetime(["2011-10-31", "2011-11-01", "2016-12-30", "2017-01-02", "2016-12-30"]), dtype="datetime64[ns]")
    tp = np.array(pd.to_datetime(["2012-01-01", "2012-01-01", "2017-12-29", "2017-01-03", "2018-01-02"]), dtype="datetime64[ns]")
    m = K.train_mask(dates, tp, np.ones(5, bool), d)
    assert m.tolist() == [False, True, True, False, False]  # окно с 01.11.2011; дата ≤ 31.12.2016; цель до 01.01.2018
    assert K.early_mask(dates, tp, np.ones(5, bool), d).tolist() == [True, True, True, True, False]


def test_forecast_rules_by_year_and_counts():
    fr, info = K.forecast(P, 5)
    t = fr[fr["ticker"] == "AAA"]
    rule = t.groupby("yakor")["pravilo"].first().to_dict()
    assert rule[2014] == "net" and rule[2015] == "rannij" and rule[2016] == "k14" and rule[2019] == "k14"
    assert t.loc[t["pravilo"] == "net", ["f", "opora"]].isna().all().all()
    assert t.loc[t["pravilo"] != "net", ["f", "opora"]].notna().all().all()
    np.testing.assert_allclose(t["opora"].dropna(), np.log(t["f"].dropna()))
    d = pd.Timestamp
    n19 = int(((P["ticker"] == "AAA") & (P["date"] < d(2018, 1, 1))).sum())
    assert info[(2019, "AAA")]["n"] == n19 - 21  # пары до 31.12.2017 без первых 21 строки (окна RV не полны)
    assert len(info[(2019, "AAA")]["coef"]) == 10


def _slow_forecast(p, h, t, y):
    """Независимая медленная реализация (циклы и нормальные уравнения) прогноза строк бумаги t года y правилом k14."""
    q = p[p["ticker"] == t].reset_index(drop=True)
    rv = q["rv"].to_numpy()
    rows = []
    for i in range(21, len(q) - h):
        if q.loc[i, "tp%d" % h] >= pd.Timestamp(y, 1, 1) or q.loc[i, "date"] >= pd.Timestamp(y - 1, 1, 1):
            continue
        rows.append(i)
    j = q["jump"].to_numpy()

    def x(i):
        lag = [j[i - k] if i >= k else 0.0 for k in (5, 6, 8, 10, 12)]
        return np.array([rv[i], rv[i - 4:i + 1].mean(), rv[i - 21:i + 1].mean(), j[i]] + lag) ** 0.625
    Z = np.array([np.r_[x(i), 1.0] for i in rows])
    yt = np.array([rv[i + h] for i in rows]) ** 0.625
    b = np.linalg.solve(Z.T @ Z, Z.T @ yt)
    te = np.flatnonzero(q["date"].dt.year.to_numpy() == y)
    te = te[(te >= 21) & (te >= 12)]
    z = np.array([np.r_[x(i), 1.0] @ b for i in te])
    bad = (z < yt.min()) | (z > 1.25 * yt.max())
    return q["date"].to_numpy()[te], np.where(bad, yt.mean(), z) ** (1 / 0.625), bad


@pytest.mark.parametrize("h", [1, 22])
def test_known_answer_against_slow_reimplementation(h):
    fr, _ = K.forecast(P, h)
    for t, y in (("BBB", 2019), ("CCC", 2020)):
        dt, f, bad = _slow_forecast(P, h, t, y)
        got = fr[(fr["ticker"] == t) & fr["date"].isin(dt)].sort_values("date")
        np.testing.assert_allclose(got["f"].to_numpy(), f, rtol=1e-7)
        assert (got["repl"].to_numpy() == bad).all()


def test_empty_and_short_tape_give_no_opora():
    short = S.synthetic_panel(start="2014-06-09", end="2014-09-30")  # меньше 100 пар
    fr, info = K.forecast(short, 5)
    assert (fr["pravilo"] == "net").all() and fr["f"].isna().all() and not info
    one = short[short["ticker"] == "AAA"].iloc[:0]
    fr0, _ = K.forecast(one.reset_index(drop=True), 5)
    assert len(fr0) == 0


def test_missing_jump_rows_have_no_opora_and_do_not_train():
    q = P.copy()
    i = q.index[(q["ticker"] == "AAA") & (q["date"] == pd.Timestamp(2019, 3, 15))][0]
    q.loc[i, "jump"] = np.nan
    fr, info = K.forecast(q, 1)
    _, info0 = K.forecast(P, 1)
    assert info0[(2021, "AAA")]["n"] - info[(2021, "AAA")]["n"] == 6  # строки i, i+5, i+6, i+8, i+10, i+12 (J_t или лаг — пропуск) в обучение не входят
    row = fr.loc[i]
    assert np.isnan(row["f"]) and row["pravilo"] == "net"
    assert fr.loc[i + 13, "f"] == fr.loc[i + 13, "f"]  # через 13 строк лаги снова конечны
    assert np.isnan(fr.loc[i + 12, "f"])  # лаг 12 дня i + 12 — строка i
