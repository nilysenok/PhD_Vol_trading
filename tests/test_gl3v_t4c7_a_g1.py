"""Р5-C7A, K7-4: Г1.1–Г1.3 — правило дубля, покрытие, МНК с свободными членами бумаг, частный R² вне выборки (известный ответ, PIT пула t⁺ < D)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import feat_h1 as FE, g1, inputs as I


def corr_with(**pairs):
    C = pd.DataFrame(np.eye(len(g1.VARS)), index=list(g1.VARS), columns=list(g1.VARS))
    for k, v in pairs.items():
        a, b = k.split("__")
        C.loc[a, b] = C.loc[b, a] = v
    return C


def test_duplicates_priority_and_strict_threshold():
    assert all(v == "" for v in g1.duplicates(corr_with()).values())
    d = g1.duplicates(corr_with(er__z1=0.95))
    assert d["SUR"].startswith("не входит: дубль") and d["ER"] == "" and d["CMP"] == "" and d["ROB"] == ""  # снимается блок с меньшим приоритетом
    assert g1.duplicates(corr_with(z1__ws=-0.95))["SUR"] != "" and g1.duplicates(corr_with(z1__ws=-0.95))["ROB"] == ""  # знак не важен
    assert all(v == "" for v in g1.duplicates(corr_with(er__z2=0.9)).values())  # ровно 0,9 — не дубль
    assert g1.duplicates(corr_with(er__z3=0.9001))["CMP"] != ""


def test_duplicates_compare_only_with_kept_blocks():
    d = g1.duplicates(corr_with(er__z2=0.95, z2__ws=0.99))
    assert d["CMP"] != "" and d["ROB"] == ""  # CMP снят, поэтому ROB с ним не сравнивается
    d2 = g1.duplicates(corr_with(z2__ws=0.99))
    assert d2["CMP"] == "" and d2["ROB"] != ""


def test_cover_verdict_threshold_five_tickers_strictly_above_20_percent():
    cov = pd.DataFrame({"доля без xWs": [0.21] * 4 + [0.20] * 3 + [0.0] * 10})
    assert g1.cover_verdict(cov) == (True, 4)
    cov.iloc[4, 0] = 0.2001
    assert g1.cover_verdict(cov) == (False, 5)


def test_coverage_known_answer():
    fr = pd.DataFrame({"ticker": ["A", "A", "B", "B"], "date": pd.to_datetime(["2018-01-03", "2019-01-03", "2018-01-03", "2019-01-03"])})
    B = pd.DataFrame({"ws": [np.nan, 1.0, np.nan, np.nan]})
    c = g1.coverage(fr, B)
    assert c.loc["A", "доля без xWs"] == 0.5 and c.loc["B", "доля без xWs"] == 1.0 and c.loc["A", "y2018"] == 1.0 and c.loc["A", "y2019"] == 0.0


def test_ols_fe_known_answer_two_tickers_exact():
    rng = np.random.default_rng(0)
    tk = np.repeat([0, 1], 50)
    x = rng.normal(size=(100, 2))
    a = np.array([1.0, -3.0])
    y = a[tk] + x @ np.array([2.0, -1.0])
    xm, tm = rng.normal(size=(7, 2)), np.array([0, 1, 0, 1, 0, 1, 1])
    p = g1.ols_fe(x, y, tk, xm, tm, 2)
    assert p == pytest.approx(a[tm] + xm @ np.array([2.0, -1.0]), abs=1e-10)


def test_ols_fe_intercept_only_and_absent_ticker():
    tk = np.array([0, 0, 1, 1])
    y = np.array([1.0, 3.0, 10.0, 20.0])
    p = g1.ols_fe(np.zeros((4, 0)), y, tk, np.zeros((3, 0)), np.array([0, 1, 2]), 3)
    assert p[:2] == pytest.approx([2.0, 15.0]) and np.isnan(p[2])


def test_variants_columns_and_keep():
    V = g1.variants(g1.PRIO)
    assert V["только a_i"] == [] and V["a_i + ℓ (база)"] == [0] and V["+ ER"] == [0, 1] and V["+ CMP"] == [0, 2, 3] and V["+ все блоки"] == list(range(7))
    assert g1.variants(("ER",))["+ оставшиеся после снятия"] == [0, 1, 6] and g1.variants(())["+ оставшиеся после снятия"] == [0, 6]


def synth(n=420, seed=0, c_er=2.0, c_ell=0.5):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=n + 1)
    fr = pd.concat([pd.DataFrame({"ticker": t, "date": days[:n], "tp": days[1:]}) for t in ("A", "B")]).sort_values(["date", "ticker"]).reset_index(drop=True)
    m = len(fr)
    B = pd.DataFrame({c: rng.normal(size=m) for c in FE.COLS})
    fr["ell"] = rng.normal(0, 0.1, m)
    fr["lk"] = 0.0
    a = fr["ticker"].map({"A": 0.3, "B": -0.4}).to_numpy()
    fr["y"] = np.exp(a + c_ell * fr["ell"].to_numpy() + c_er * B["er"].to_numpy())
    return fr, B


def late_month(fr):
    return I.month_starts(fr["date"])[-3]  # к этому месяцу пул — заведомо больше 252 дат


def test_month_sse_known_answer_block_explains_target():
    fr, B = synth()
    A, V = g1.prep(fr, B), g1.variants(g1.PRIO)
    D = late_month(fr)
    sse, n = g1.month_sse(A, D, V)
    assert n > 0 and sse["+ ER"] < 0.05 * sse["a_i + ℓ (база)"]  # ER несёт почти всю дисперсию цели
    assert sse["+ CMP"] > 0.9 * sse["a_i + ℓ (база)"]  # шум, не связанный с целью, ничего не даёт
    assert sse["+ все блоки"] <= sse["+ ER"] * 1.5


def test_month_sse_inactive_when_pool_below_252_dates():
    fr, B = synth(300)
    A = g1.prep(fr, B)
    assert g1.month_sse(A, I.month_starts(fr["date"])[2], g1.variants(g1.PRIO)) is None


def test_month_sse_pool_is_strictly_closed_pairs_and_ignores_future():
    fr, B = synth()
    A, V = g1.prep(fr, B), g1.variants(g1.PRIO)
    D = late_month(fr)
    base, _ = g1.month_sse(A, D, V)
    # (а) пара, закрывающаяся ровно в D (t⁺ = D), в пул не входит: порча её цели результат не меняет
    edge = np.flatnonzero(A["tp"] == np.datetime64(D))
    assert len(edge) == 2
    A2 = {k: v.copy() for k, v in A.items()}
    A2["y"][edge] += 7.0
    assert g1.month_sse(A2, D, V)[0] == base
    # (б) цели строк после месяца D (и признаки) не читаются
    nxt = np.flatnonzero(A["ym"] > D.year * 100 + D.month)
    A3 = {k: v.copy() for k, v in A.items()}
    A3["y"][nxt] += 9.0
    A3["X"][nxt] += 5.0
    assert g1.month_sse(A3, D, V)[0] == base
    # (в) цель строки самого месяца — это оцениваемая величина, она меняет SSE
    cur = np.flatnonzero(A["ym"] == D.year * 100 + D.month)
    A4 = {k: v.copy() for k, v in A.items()}
    A4["y"][cur] += 1.0
    assert g1.month_sse(A4, D, V)[0] != base


def test_month_sse_blocks_are_standardised_scale_and_shift_free():
    fr, B = synth()
    D = late_month(fr)
    A, V = g1.prep(fr, B), g1.variants(g1.PRIO)
    base, _ = g1.month_sse(A, D, V)
    A2 = {k: v.copy() for k, v in A.items()}
    A2["X"][:, 1:6] = A2["X"][:, 1:6] * 13.0 + 5.0  # масштаб и сдвиг блоков: после стандартизации по пулу бумаги результат тот же
    got = g1.month_sse(A2, D, V)[0]
    assert all(got[k] == pytest.approx(base[k], rel=1e-9) for k in V)


def test_partial_r2_table_known_answer_and_identities():
    fr, B = synth()
    t, nm = g1.partial_r2(fr, B)
    assert nm > 0 and t.loc["a_i + ℓ (база)", "R² против базы"] == 0.0
    assert t.loc["+ ER", "R² против базы"] > 0.9 and abs(t.loc["+ CMP", "R² против базы"]) < 0.02
    assert t.loc["+ оставшиеся после снятия", "SSE"] == pytest.approx(t.loc["+ все блоки", "SSE"], rel=1e-12)  # тот же набор столбцов в ином порядке: равенство до округления
    t2, _ = g1.partial_r2(fr, B, keep=("ER",))
    assert t2.loc["+ оставшиеся после снятия", "SSE"] <= t2.loc["+ CMP", "SSE"]  # ER + r лучше, чем ℓ + CMP на этой синтетике
    assert t.attrs["months"] == nm and t.attrs["n"] > 0


def test_real_g11_g12_dev_frame_numbers():
    fr, B = g1.load()
    assert len(fr) == len(B) == 21454 and B["ws"].isna().mean() < 0.05 and B["r"].between(0, 1).all()
    C = g1.corr_pooled(B)
    assert all(v == "" for v in g1.duplicates(C).values()) and C.loc["z1", "r"] == pytest.approx(0.732, abs=5e-3)
    ok, n = g1.cover_verdict(g1.coverage(fr, B))
    assert ok and n == 2  # LSRG, PHOR: нет xWs весь 2017 год


def test_real_g13_headline_numbers():
    fr, B = g1.load()
    t, nm = g1.partial_r2(fr, B)
    assert nm == 47 and t.attrs["n"] == 16830
    assert t.loc["+ ER", "R² против базы"] == pytest.approx(0.0231, abs=5e-4) and t.loc["+ все блоки", "R² против базы"] == pytest.approx(0.0305, abs=5e-4)
