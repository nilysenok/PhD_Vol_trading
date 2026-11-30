"""Р7-K9: подложенные ошибки карточек C9 и ARH9 (О1, О3–О5, О9, вес ⅓): каждое свойство проходит на боевой функции и падает на мутанте. Мутанты — подмены функций в копии (monkeypatch), боевой код не правится."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c9 import kadr9 as K, perm9 as PM, stupeni as ST
from tests.gl3v_t4c9_helpers import make_frame


# ---- свойства (True — честно) ----
def prop_shift(fn) -> bool:
    tk = np.repeat([0, 1], 300)
    d = np.tile(pd.bdate_range("2017-01-02", periods=300).to_numpy("datetime64[ns]"), 2)
    x = np.arange(600, dtype=float)
    s = fn(x, tk, d)
    return bool((s[:252] == 0).all() and (s[300:552] == 0).all() and np.array_equal(s[252:300], x[0:48]) and np.array_equal(s[552:], x[300:348]))


def prop_lev_mean_excludes_row(fn) -> bool:
    rng = np.random.default_rng(1)
    tk = np.zeros(400, int)
    d = pd.bdate_range("2017-01-02", periods=400).to_numpy("datetime64[ns]")
    x = rng.normal(0, 1, 400)
    x2 = x.copy()
    x2[300] += 10.0
    return bool(fn(x, tk, d)[300] == fn(x2, tk, d)[300])


def prop_class_pit(fn) -> bool:
    fr = make_frame(1, nt=5, seed=7)
    D = np.datetime64("2019-06-01")
    a = fn(fr["tk"], fr["d"], fr["tp"], fr["y"], fr["b0"], fr["cls"])
    b = fn(fr["tk"], fr["d"], fr["tp"], np.where(fr["tp"] >= D, fr["y"] * 3.0, fr["y"]), fr["b0"], fr["cls"])
    m = fr["d"].astype("datetime64[M]") == D.astype("datetime64[M]")
    return bool(np.array_equal(a[0][m], b[0][m]) and np.array_equal(a[1][m], b[1][m]))


def prop_perm_is_blockwise(fn) -> bool:
    tk = np.zeros(220, int)
    x = np.arange(220, dtype=float)
    p = fn(x, tk, 5)
    ch = p.reshape(10, 22)
    whole = all(np.array_equal(c, np.arange(c[0], c[0] + 22)) and c[0] % 22 == 0 for c in ch)          # каждый кусок — целый исходный блок
    order = (ch[:, 0] // 22).astype(int)
    cyclic = any(np.array_equal(order, np.roll(np.arange(10), s)) for s in range(10))               # циклический сдвиг блоков — это не перестановка
    return bool(sorted(p) == sorted(x) and whole and not cyclic)


# ---- мутанты ----
def shift_roll(x, tk, d, k=252, fill=0.0):
    return np.roll(np.asarray(x, float), k)


def shift_251(x, tk, d, k=252, fill=0.0):
    return ST.shifted(x, tk, d, k=251, fill=fill)


def lev_with_row(diff, tk, d, win=252, min_periods=60):
    diff = np.asarray(diff, float)
    return pd.Series(diff).rolling(win, min_periods=min_periods).mean().fillna(0.0).to_numpy()          # окно со строкой d


def class_whole_sample(tk, d, tp, y, lnf, cls, **_):
    u = np.log(np.asarray(y, float)) - np.asarray(lnf, float)
    lcs = np.zeros(len(u))
    for s in np.unique(cls):
        lcs[cls == s] = u[cls == s].mean()
    return lcs, np.full(len(u), u.mean())


def class_closed_plus_one(tk, d, tp, y, lnf, cls, **_):
    tpa, da = np.asarray(tp, "datetime64[ns]"), np.asarray(d, "datetime64[ns]")
    per = da.astype("datetime64[M]")
    u = np.log(np.asarray(y, float)) - np.asarray(lnf, float)
    lcs, lca = np.zeros(len(u)), np.zeros(len(u))
    for P in np.unique(per):
        rows = per == P
        pool = tpa < (P + 1).astype("datetime64[ns]")                         # пул с парами месяца D (закрыто + 1)
        if len(np.unique(tpa[pool])) < 252:
            continue
        lca[rows] = u[pool].mean()
        lcs[rows] = u[pool].mean()
    return lcs, lca


def perm_roll(x, tk, seed, blk=22):
    return np.roll(np.asarray(x, float), blk * (seed + 1))


def test_prop_shift_catches_roll_and_251():
    assert prop_shift(ST.shifted)
    assert not prop_shift(shift_roll) and not prop_shift(shift_251)


def test_prop_lev_mean_catches_window_with_row_d():
    assert prop_lev_mean_excludes_row(ST.lev_mean)
    assert not prop_lev_mean_excludes_row(lev_with_row)


def test_prop_class_pit_catches_whole_sample_and_closed_plus_one():
    assert prop_class_pit(ST.class_level)
    assert not prop_class_pit(class_whole_sample) and not prop_class_pit(class_closed_plus_one)


def test_prop_perm_catches_np_roll():
    assert prop_perm_is_blockwise(PM.perm_block)
    assert not prop_perm_is_blockwise(perm_roll)


def test_weight_is_one_third_fixed_not_from_data():
    fr = make_frame(22, nt=3)
    fr["p5"] = fr["b0"] + 0.9
    assert ST.KAPPA == pytest.approx(1 / 3)
    assert np.allclose(ST.hs22(fr), (2 * fr["b0"] + fr["p5"]) / 3, atol=1e-15, rtol=0)
    assert np.allclose(ST.hs22(fr) - fr["b0"], 0.3, atol=1e-12)                # поправка ровно ⅓·0,9
    fr5 = make_frame(5, nt=3)
    assert np.allclose(ST.f5c(fr5["b0"], fr5["hh"]) - fr5["b0"], (fr5["hh"] - fr5["b0"]) / 3, atol=1e-14)


def test_f5cl_f5c_use_hh_of_the_same_date_o1_join_by_date_not_tp():
    k = pd.DataFrame({"date": pd.to_datetime(["2020-01-06", "2020-01-07"]), "ticker": ["A", "A"]})
    o = k.copy()
    o["tp"] = o["date"] + pd.Timedelta(days=5)
    v = np.array([1.0, 2.0])
    by_date, _ = K.join_key(k, o, v, 0.0)
    by_tp, _ = K.join_key(k, o, v, 0.0, by="tp")
    assert by_date.tolist() == [1.0, 2.0] and by_tp.tolist() == [0.0, 0.0]     # соединение по t⁺ потеряло бы строки того же d — мутант виден
