"""М17 (Р1-A): известный ответ на дробях — 17 бумаг с разным числом строк; М17 ≠ D2 ≠ D1; отказы; через `align`."""
from __future__ import annotations

import math
import statistics

import numpy as np
import pandas as pd
import pytest

import gl3v_m17_helpers as H

M = H.real("m17")
EV = H.real("evalq")
TOL = 1e-12


@pytest.fixture(autouse=True)
def clean_mutants():
    yield
    H.drop_mutants()


def test_known_m17_differs_from_d2_and_d1():
    rs, L = H.rows(), H.frame()
    ex = H.exact(rs, H.YEARS)
    T = M.per_ticker(L, ["a"], H.YEARS)
    assert len(T) == 17 and set(H.n_of(k, yi) for k in range(17) for yi in range(4)) == {1, 2, 3, 4, 5}
    for t, q in ex["Q"].items():
        assert abs(T.loc[t, "a"] - float(q)) < TOL, t
    m17 = float(M.m17(T)["a"])
    d2, d1 = float(EV.d2(L, ["a"], H.YEARS)["a"]), float(EV.d1(L, ["a"], H.YEARS)["a"])
    assert abs(m17 - float(ex["M"])) < TOL and abs(d2 - float(ex["D2"])) < TOL and abs(d1 - float(ex["D1"])) < TOL
    assert min(abs(m17 - d2), abs(m17 - d1)) > 1e-3 and abs(d2 - d1) > 1e-4, (m17, d2, d1)
    assert len(set(ex["Q"].values())) == 17  # имена бумаг крайних значений однозначны


def test_robust_known_median_min_max_std_ddof1():
    ex = H.exact(H.rows(), H.YEARS)
    q = [float(v) for v in ex["Q"].values()]
    r = M.robust(H.frame(), ["a", "b"], H.YEARS, base="b")["a"]
    assert abs(r["median"] - statistics.median(q)) < TOL
    assert abs(r["std"] - statistics.stdev(q)) < TOL  # ddof = 1
    assert abs(r["std"] - statistics.pstdev(q)) > 1e-3, "ddof 0 и 1 должны различаться на этих данных"
    assert abs(r["min"] - min(q)) < TOL and abs(r["max"] - max(q)) < TOL
    assert r["min_ticker"] == min(ex["Q"], key=ex["Q"].get) and r["max_ticker"] == max(ex["Q"], key=ex["Q"].get)
    assert r["n_tickers"] == 17 and abs(r["m17"] - float(ex["M"])) < TOL


def test_loto_known_answer():
    ex = H.exact(H.rows(), H.YEARS)
    Q = {t: float(v) for t, v in ex["Q"].items()}
    loto = {t: (sum(Q.values()) - v) / 16 for t, v in Q.items()}  # среднее 16 остальных (независимо: пересчёт без бумаги)
    for t in Q:
        rest = [v for u, v in Q.items() if u != t]
        assert abs(loto[t] - sum(rest) / 16) < TOL
    r = M.robust(H.frame(), ["a"], H.YEARS)["a"]["loto"]
    assert abs(r["min"] - min(loto.values())) < TOL and abs(r["max"] - max(loto.values())) < TOL
    assert abs(r["range"] - (max(loto.values()) - min(loto.values()))) < TOL
    assert r["min_ticker"] == min(loto, key=loto.get) and r["max_ticker"] == max(loto, key=loto.get)
    # бумага с наибольшей Q при удалении даёт наименьшее LOTO
    assert r["min_ticker"] == max(Q, key=Q.get) and r["max_ticker"] == min(Q, key=Q.get)


def test_crises_known_answer():
    rs = H.rows()
    r = M.robust(H.frame(), ["a"], H.YEARS)["a"]["crisis"]
    want = {"без 2020": (2019, 2021, 2022), "без 2022": (2019, 2020, 2021), "только 2020": (2020,), "только 2022": (2022,)}
    assert set(r) == set(want)
    for k, ys in want.items():
        assert abs(r[k] - float(H.exact(rs, ys)["M"])) < TOL, k
    assert len({round(v, 6) for v in r.values()}) == 4  # кризисы действительно различаются


def test_crisis_year_absent_gives_nan_for_only_and_all_for_drop():
    L = H.frame([x for x in H.rows() if x[1] != 2022])
    r = M.robust(L, ["a"], H.YEARS)["a"]["crisis"]
    assert math.isnan(r["только 2022"]) and not math.isnan(r["без 2022"])
    assert abs(r["без 2022"] - float(H.exact(H.rows(), (2019, 2020, 2021))["M"])) < TOL


def test_by_year_known_and_year_without_a_ticker_is_nan():
    rs = H.rows()
    yr, ny = M.m17_by_year(H.frame(), ["a"], H.YEARS)
    for y in H.YEARS:
        assert abs(yr.loc[y, "a"] - float(H.exact(rs, (y,))["M"])) < TOL and int(ny[y]) == 17
    rs16 = [x for x in rs if not (x[0] == "Z16" and x[1] == 2021)]
    yr, ny = M.m17_by_year(H.frame(rs16), ["a"], H.YEARS)
    assert np.isnan(yr.loc[2021, "a"]) and int(ny[2021]) == 16
    assert all(not np.isnan(yr.loc[y, "a"]) for y in (2019, 2020, 2022))
    # окно из четырёх лет бумагу Z16 всё равно видит (у неё есть другие годы) — М17 окна считается на 17
    assert M.robust(H.frame(rs16), ["a"], H.YEARS)["a"]["n_tickers"] == 17


def test_verdict_better_worse_equal_and_orientation():
    L = H.frame()
    r = M.robust(L, ["a", "b"], H.YEARS, base="b")
    assert (r["a"]["n_impr"], r["a"]["n_worse"], r["a"]["n_eq"]) == (6, 8, 3)  # delta: 6 лучше, 8 хуже, 3 равно
    assert (r["b"]["n_impr"], r["b"]["n_worse"], r["b"]["n_eq"]) == (None, None, None)  # база против себя не считается
    swapped = M.robust(L.rename(columns={"a": "b", "b": "a"}), ["a", "b"], H.YEARS, base="b")["a"]
    assert (swapped["n_impr"], swapped["n_worse"], swapped["n_eq"]) == (8, 6, 3)  # перестановка меняет знак
    ex = H.exact(H.rows(), H.YEARS)
    impr = sum(1 for t in ex["Q"] if ex["Qb"][t] - ex["Q"][t] > 0)
    assert impr == 6 and sum(1 for t in ex["Q"] if ex["Qb"][t] == ex["Q"][t]) == 3


def test_verdict_tolerance_noise_is_equal_not_better():
    L = H.frame().assign(b=lambda d: d["a"] + 1e-13)
    r0 = M.robust(L, ["a", "b"], H.YEARS, base="b")["a"]
    r1 = M.robust(L, ["a", "b"], H.YEARS, base="b", tol=1e-9)["a"]
    assert (r0["n_impr"], r0["n_eq"]) == (17, 0)
    assert (r1["n_impr"], r1["n_worse"], r1["n_eq"]) == (0, 0, 17)
    L2 = H.frame().assign(b=lambda d: d["a"] + 1e-6)  # разность 1e-6 > tol 1e-9 — «лучше», не «равно»
    r2 = M.robust(L2, ["a", "b"], H.YEARS, base="b", tol=1e-9)["a"]
    assert (r2["n_impr"], r2["n_worse"], r2["n_eq"]) == (17, 0, 0)


@pytest.mark.parametrize("skip", [(16,), (0, 5)])
def test_refusal_fewer_than_17_tickers(skip):
    L = H.frame(H.rows(skip=skip))
    with pytest.raises(M.M17Refusal, match="бумаг"):
        M.m17(M.per_ticker(L, ["a"], H.YEARS))
    with pytest.raises(M.M17Refusal):
        M.robust(L, ["a"], H.YEARS)


def test_refusal_more_than_17_and_ticker_without_rows_in_window():
    extra = H.rows() + [("Z99", 2019, H.F(1, 2), H.F(0))]
    with pytest.raises(M.M17Refusal):
        M.m17(M.per_ticker(H.frame(extra), ["a"], H.YEARS))
    only_old = H.frame([x for x in H.rows() if x[0] != "Z03" or x[1] == 2019])
    assert M.robust(only_old, ["a"], H.YEARS)["a"]["n_tickers"] == 17  # есть строки в одном году — бумага входит
    with pytest.raises(M.M17Refusal):  # окно, где у бумаги Z03 строк нет: 16
        M.m17(M.per_ticker(only_old, ["a"], (2020, 2021)))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_refusal_nonfinite_loss_even_in_one_row(bad):
    L = H.frame()
    L.loc[0, "a"] = bad
    with pytest.raises(M.M17Refusal, match="не конечна"):
        M.per_ticker(L, ["a"], H.YEARS)
    with pytest.raises(M.M17Refusal):
        M.robust(L, ["a"], H.YEARS)


def test_refusal_nan_in_ticker_table():
    T = M.per_ticker(H.frame(), ["a"], H.YEARS)
    T.iloc[3, 0] = np.nan
    with pytest.raises(M.M17Refusal, match="нет значения"):
        M.m17(T)


def test_nonfinite_outside_window_does_not_refuse():
    L = H.frame()
    L.loc[L["year"] == 2022, "a"] = np.nan
    assert abs(float(M.per_ticker(L, ["a"], (2019, 2020, 2021)).mean().iloc[0]) - float(H.exact(H.rows(), (2019, 2020, 2021))["M"])) < TOL


# ---- через align (боевой путь): потеря r − ln r − 1 считается независимо на math ----
def test_through_align_m17_differs_from_d2_and_matches_truth():
    tr = H.align_truth()
    A = EV.align({"m": H.align_frame()})
    m17 = float(M.m17(M.per_ticker(A, ["m"], (2019, 2020)))["m"])
    d2 = float(EV.d2(A, ["m"], (2019, 2020))["m"])
    assert abs(m17 - tr["M"]) < TOL and abs(d2 - tr["D2"]) < TOL and abs(m17 - d2) > 1e-3
    T = M.per_ticker(A, ["m"], (2019, 2020))
    assert all(abs(T.loc[t, "m"] - v) < TOL for t, v in tr["Q"].items())


def test_through_align_ticker_with_nonpositive_rv_is_refusal_not_silent_drop():
    A = EV.align({"m": H.align_frame(skip=(16,))})  # rv ≤ 0 у всех строк бумаги: align исключает строки
    assert A["ticker"].nunique() == 16
    with pytest.raises(M.M17Refusal):
        M.robust(A, ["m"], (2019, 2020))


def test_align_rejects_different_keys_not_intersection():
    f = H.align_frame()
    g = f.iloc[1:].copy()  # у второго ряда нет одной строки
    with pytest.raises(EV.KeyMismatch):
        EV.align({"a": f, "b": g})
