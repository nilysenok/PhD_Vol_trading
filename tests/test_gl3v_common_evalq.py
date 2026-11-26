"""L0-T: оценка шкалой О (evalq): QLIKE, строгое выравнивание, D1/D2, 2026, преимущество; известные ответы и мутанты."""
from __future__ import annotations

import gl3v_helpers as H
import numpy as np
import pandas as pd
import pytest


def _fr(rv, f, dates=None, tick="A"):
    n = len(rv)
    dates = dates if dates is not None else pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"date": dates, "ticker": tick, "rv": rv, "f": f})


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"ожидалось {exc.__name__}")


def props(e):
    # QLIKE: r − ln r − 1, r = rv/f; ноль при f = rv; асимметрия
    q = e.qlike([1.0, 2.0, 1.0], [1.0, 1.0, 2.0])
    assert np.allclose(q, [0.0, 1 - np.log(2), 0.5 + np.log(2) - 1]) and abs(q[1] - 0.3068528194400547) < 1e-12
    assert (e.qlike([0.5, 3.0], [1.0, 1.0]) > 0).all()
    # from_saved
    s = pd.DataFrame({"date": ["2020-01-01"], "ticker": ["A"], "rv_actual": [2.0], "rv_pred": [3.0], "z": [0]})
    o = e.from_saved(s)
    assert list(o.columns) == ["date", "ticker", "rv", "f"] and o["rv"].iloc[0] == 2.0 and o["f"].iloc[0] == 3.0
    # align: одинаковые ключи — широкая таблица, строки отсортированы, год
    base = _fr([1.0, 2.0, 4.0], [1.0, 1.0, 2.0])
    other = _fr([1.0, 2.0, 4.0], [2.0, 2.0, 4.0]).iloc[::-1]
    L = e.align({"m1": base, "m2": other})
    assert list(L.columns) == ["date", "ticker", "rv", "year", "m1", "m2"] and len(L) == 3
    assert L["date"].is_monotonic_increasing and (L["year"] == 2020).all()
    assert np.allclose(L["m1"], e.qlike([1, 2, 4], [1, 1, 2])) and np.allclose(L["m2"], e.qlike([1, 2, 4], [2, 2, 4]))
    # rv <= 0 исключается у всех рядов одинаково (а не вызывает расхождения и не даёт inf)
    z = _fr([0.0, 2.0, -1.0, 4.0], [1.0, 1.0, 1.0, 2.0])
    z2 = _fr([0.0, 2.0, -1.0, 4.0], [3.0, 1.0, 5.0, 2.0])
    Lz = e.align({"a": z, "b": z2})
    assert len(Lz) == 2 and np.isfinite(Lz[["a", "b"]].to_numpy()).all() and list(Lz["rv"]) == [2.0, 4.0]
    # строгое выравнивание: не пересечение, а ошибка
    _raises(e.KeyMismatch, lambda: e.align({"a": base, "b": base.iloc[:2]}))
    _raises(e.KeyMismatch, lambda: e.align({"a": base.iloc[:2], "b": base}))
    shifted = base.copy()
    shifted["date"] = shifted["date"] + pd.Timedelta(days=1)
    _raises(e.KeyMismatch, lambda: e.align({"a": base, "b": shifted}))
    other_t = base.copy()
    other_t["ticker"] = "B"
    _raises(e.KeyMismatch, lambda: e.align({"a": base, "b": other_t}))
    bad_rv = base.copy()
    bad_rv.loc[1, "rv"] = 2.0000001
    _raises(e.KeyMismatch, lambda: e.align({"a": base, "b": bad_rv}))
    ok_rv = base.copy()
    ok_rv.loc[1, "rv"] = 2.0 * (1 + 1e-12)
    assert len(e.align({"a": base, "b": ok_rv})) == 3
    _raises(e.KeyMismatch, lambda: e.align({"a": base, "b": pd.concat([base, base.iloc[[0]]], ignore_index=True)}))
    _raises(e.KeyMismatch, lambda: e.align({"a": pd.concat([base, base.iloc[[0]]], ignore_index=True)}))
    for badf in (0.0, -1.0, np.nan, np.inf):
        w = base.copy()
        w.loc[0, "f"] = badf
        _raises(e.KeyMismatch, lambda: e.align({"a": base, "b": w}))
        _raises(e.KeyMismatch, lambda: e.align({"b": w, "a": base}))
    _raises(e.KeyMismatch, lambda: e.align({}))
    # D1 (среднее годовых) ≠ D2 (пул строк); годы вне 2017–2025 в них не входят; 2026 — отдельно
    dts = pd.to_datetime(["2016-06-01", "2017-06-01"] + ["2018-06-01", "2018-06-04", "2018-06-05"] + ["2026-01-05", "2026-01-06"])
    A = pd.DataFrame({"date": dts, "ticker": "A", "rv": 1.0, "f": 1.0})
    # потери задаём через f: qlike(1, f) = 1/f + ln f − 1
    target = np.array([9.0, 1.0, 3.0, 3.0, 3.0, 5.0, 7.0])
    L2 = e.align({"m": A})
    L2["m"] = target
    assert abs(e.d1(L2, ["m"])["m"] - 2.0) < 1e-12, "D1 = (1 + 3)/2: годы 2017 и 2018, без 2016 и 2026"
    assert abs(e.d2(L2, ["m"])["m"] - (1 + 9) / 4) < 1e-12, "D2 = пул 4 строк 2017–2018"
    assert abs(e.y2026(L2, ["m"])["m"] - 6.0) < 1e-12 and np.isnan(e.y2026(L2[L2["year"] < 2026], ["m"])["m"])
    by = e.by_year(L2, ["m"])
    assert by.loc[2018, "m"] == 3.0 and by.loc[2016, "m"] == 9.0
    assert abs(e.d1(L2, ["m"], years=(2016, 2017))["m"] - 5.0) < 1e-12
    t = e.table(L2, ["m"])
    assert list(t.columns) == ["D1", "D2", "Y2026", "n"] and t.loc["m", "n"] == 4 and abs(t.loc["m", "Y2026"] - 6.0) < 1e-12
    # по бумагам
    B = L2.copy()
    B.loc[B.index[[1, 2]], "ticker"] = "Z"
    bt = e.by_ticker(B, ["m"])
    assert abs(bt.loc["Z", "m"] - 2.0) < 1e-12 and abs(bt.loc["A", "m"] - 3.0) < 1e-12 and 9.0 not in bt["m"].tolist()
    # относительное преимущество (1 − Q_A/Q_B)·100: положительное — A лучше
    assert abs(e.rel_adv(0.8, 1.0) - 20.0) < 1e-12 and e.rel_adv(1.2, 1.0) < 0 and abs(e.rel_adv(1.0, 1.0)) < 1e-15


def test_evalq_real():
    props(H.real("evalq"))


MUTANTS = {
    "qlike_sign": [("return r - np.log(r) - 1.0", "return r + np.log(r) - 1.0")],
    "qlike_ratio_inverted": [("r = np.asarray(rv, dtype=float) / np.asarray(f, dtype=float)", "r = np.asarray(f, dtype=float) / np.asarray(rv, dtype=float)")],
    "align_keeps_rv_zero": [('d = df[df["rv"] > 0].copy()', 'd = df[df["rv"] >= 0].copy()')],
    "align_no_rv_filter": [('d = df[df["rv"] > 0].copy()', "d = df.copy()")],
    "align_no_dup_check": [('        if d.duplicated(["date", "ticker"]).any():\n            raise KeyMismatch(f"{name}: дубли ключей")\n', "")],
    "align_f_zero_allowed": [('(d["f"] > 0).all()', '(d["f"] >= 0).all()')],
    "align_f_nan_allowed": [('np.isfinite(d["f"]).all() and (d["f"] > 0).all()', '(d["f"] > 0).all()')],
    "align_no_length_check": [("len(d) != len(base) or ", "")],
    "align_no_date_check": [('not (d["date"].values == base["date"].values).all() \\\n                    or ', "")],
    "align_no_ticker_check": [('\\\n                    or not (d["ticker"].values == base["ticker"].values).all():', ":")],
    "align_rv_tolerance_loose": [("rtol=1e-9", "rtol=1e-3")],
    "align_no_rv_check": [('            if not np.allclose(d["rv"].values, base["rv"].values, rtol=1e-9, atol=0):\n                raise KeyMismatch(f"{name}: факт rv не совпадает с {first}")\n', "")],
    "d1_is_pooled": [("    return by.loc[[y for y in years if y in by.index]].mean()", '    return L[L["year"].isin(list(years))][list(names)].mean()')],
    "d1_years_include_all": [("    return by.loc[[y for y in years if y in by.index]].mean()", "    return by.mean()")],
    "d2_is_mean_of_years": [('    return L[L["year"].isin(list(years))][list(names)].mean()\n\n\ndef y2026', '    return by_year(L, names).loc[list(years)].mean()\n\n\ndef y2026')],
    "years_d1_with_2026": [("range(2017, 2026)", "range(2017, 2027)")],
    "y2026_wrong_year": [('L["year"] == 2026', 'L["year"] == 2025')],
    "rel_adv_inverted": [("(1.0 - q_a / q_b) * 100.0", "(1.0 - q_b / q_a) * 100.0")],
    "rel_adv_not_percent": [("(1.0 - q_a / q_b) * 100.0", "(1.0 - q_a / q_b)")],
    "table_n_all_rows": [('n = int(L["year"].isin(YEARS_D1).sum())', "n = len(L)")],
    "by_ticker_all_years": [('return L[L["year"].isin(list(years))].groupby("ticker")', 'return L.groupby("ticker")')],
}


@pytest.mark.parametrize("tag", sorted(MUTANTS))
def test_evalq_mutant_caught(tag):
    mod = H.mutant("evalq", *MUTANTS[tag], tag=tag)
    with pytest.raises(Exception):
        props(mod)
