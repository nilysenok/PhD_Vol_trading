"""Р7-C12, K12-2: известные ответы цикла 12 на синтетике — перечень пар и N, вложения (HGr = HG побитно, F5r = F5c, HS22r = HS22, walk12 = walk10), формулы сдвига и PIT-среднего ℓ5, к2-перестановки, (42), правила 1–9.
Боевых данных и реестра не касается; кадры — `tests/gl3v_t4c12_helpers.py`."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4c10 import form10 as F, walk10 as WK10
from models_v2.gl3v.t4c12 import calc12 as CA, ladder12 as LD, ser12 as SE, stat12 as S, walk12 as WK
from models_v2.gl3v.t4c9 import perm9 as P9
from tests.gl3v_t4c12_helpers import frame1, frame5, frame22


def bits(x):
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


# ---------- перечень ----------
def test_ladder_counts_and_n():
    assert {h: len(LD.registered(h)) for h in LD.HS} == {1: 9, 5: 3, 22: 4}
    assert len(LD.all_registered()) == 16 and LD.n_comparisons() == 13
    assert all(LD.pid(h, "B0") in LD.registered(h) and LD.pid(h, "G") in LD.registered(h) for h in LD.HS)
    assert all(LD.note_of(h, "G").startswith(LD.G_NOTE) for h in LD.HS)


# ---------- walk12 ----------
@pytest.fixture(scope="module")
def f1():
    return frame1()


def test_walk12_equals_walk10_bitwise_on_default_params(f1):
    a, sa = WK.walk_g(f1["d"], f1["tp"], f1["tk"], f1["y"], f1["b0"], f1["x13"], 1, range(2017, 2022))
    assert np.array_equal(bits(a), bits(f1["hg"]))
    assert [s["point"] for s in sa] == [s["point"] for s in WK10.walk_g(f1["d"], f1["tp"], f1["tk"], f1["y"], f1["b0"], f1["x13"], 1, "gbm", range(2017, 2022))[1]]


def test_walk12_does_not_touch_module_params(f1):
    before = dict(F.GBM_P)
    SE.walk(f1, f1["x13"], [-1] * 13)
    assert F.GBM_P == before and "monotone_constraints" not in F.GBM_P


def test_year_without_pool_is_hh_bitwise(f1):
    eta, sn = SE.walk(f1, f1["x13"])
    k = f1["d"] < np.datetime64("2017-01-01")
    assert np.array_equal(eta[k], f1["b0"][k])
    assert sn[0]["year"] == 2017 and sn[0]["n_dates"] >= WK10.MIN_DATES


def test_right_monotone_sign_beats_wrong_sign(f1):
    """Известный ответ: ln y растёт с x_a (+0,35): ограничение +1 на столбце 0 видит сигнал, −1 — нет."""
    from models_v2.gl3v.t4c7 import walk as W
    ok = [0] * 13
    right, wrong = list(ok), list(ok)
    right[0], wrong[0] = 1, -1
    mr = W.m17(f1["y"], SE.walk(f1, f1["x13"], right)[0], f1["tk"])
    mw = W.m17(f1["y"], SE.walk(f1, f1["x13"], wrong)[0], f1["tk"])
    assert mr < mw


# ---------- ℓ5: сдвиг, PIT-среднее, перестановки ----------
def test_shift_l5_252_no_wrap(f1):
    s = SE.shift_l5(f1)
    for i in SE.ST.order_of(f1["tk"], f1["d"]):
        assert np.isnan(s[i[:252]]).all()
        assert np.array_equal(s[i[252:]], f1["l5"][i[:-252]])


def test_past_mean_is_pit_and_has_minimum(f1):
    x = f1["l5"]
    m = SE.past_mean(x, f1["tk"], f1["d"])
    i = SE.ST.order_of(f1["tk"], f1["d"])[0]
    assert np.isnan(m[i[:60]]).all() and np.isfinite(m[i[60]])
    assert np.isclose(m[i[300]], x[i[300 - 252:300]].mean())            # строки < d, окно 252
    x2 = x.copy()
    x2[i[300]] += 5.0                                                    # значение дня d не входит в среднее дня d
    assert np.array_equal(bits(SE.past_mean(x2, f1["tk"], f1["d"])[i[:301]]), bits(m[i[:301]]))
    assert m[i[301]] != SE.past_mean(x2, f1["tk"], f1["d"])[i[301]]


def test_perm_l5_block_within_ticker_and_deterministic(f1):
    p = SE.perm_l5(f1, 3)
    assert np.array_equal(p, SE.perm_l5(f1, 3)) and not np.array_equal(p, f1["l5"]) and not np.array_equal(p, SE.perm_l5(f1, 4))
    for t in np.unique(f1["tk"]):
        k = f1["tk"] == t
        assert np.array_equal(np.sort(p[k]), np.sort(f1["l5"][k]))
    assert P9.BLOCK == 22


# ---------- h5, h22: вложения ----------
def test_h5_nesting_f5s_with_r2_is_f5c():
    fr = frame5()
    ser = SE.h5_series(fr)
    assert np.abs(ser["F5r"] - ser["B0"]).max() <= 1e-12
    fr2 = dict(fr, l4=fr["lr2"])
    assert np.abs(SE.h5_series(fr2)["F5s"] - ser["B0"]).max() <= 1e-12
    assert np.abs(ser["F5s"] - ser["B0"]).max() > 1e-3                  # иная L — иной ряд


def test_h22_nesting_hs22s_with_k3_is_hs22_and_ss_uses_p5s():
    fr = frame22()
    ser = SE.h22_series(fr)
    assert np.abs(ser["HS22r"] - ser["B0"]).max() <= 1e-12
    assert np.abs(SE.h22_series(dict(fr, xkc=fr["xk3"]))["HS22s"] - ser["B0"]).max() <= 1e-12
    assert np.abs(ser["HS22ss"] - ser["HS22s"] - (fr["p5s"] - fr["p5"]) / 3.0).max() <= 1e-12


# ---------- (42) ----------
def test_simp_known_answers():
    fr = frame5()
    ser = SE.h5_series(fr)
    same = S.simp(fr["key"], 5, ser["B0"], ser["B0"])
    assert same["loss_pct"] == 0.0 and same["pass"] and abs(same["upper90_ref"]) < 1e-9
    worse = S.simp(fr["key"], 5, ser["B0"], ser["B0"] + 0.3)           # систематический сдвиг ln F на +0,3: потеря много больше 0,5 %
    assert worse["loss_pct"] > 0.5 and not worse["pass"]


# ---------- правила 1–9 ----------
def test_h5_rule6_pass_and_fail(monkeypatch):
    fr = frame5()
    u = CA.compute_h5(fr, True, False, lambda *_: None)
    assert u["exact"] in ("B0", "F5s") and u["simple"] in ("B0", "F5s") and set(u["series"]) >= {"B0", "F5s", "F"}
    fr2 = dict(fr, l4=fr["lr2"])                                         # F5s ≡ F5c: потеря 0 — (42) пройден; точная — не хуже по М17 (равны: остаётся F5c)
    u2 = CA.compute_h5(fr2, True, False, lambda *_: None)
    assert u2["simp"]["F5s"]["pass"] and u2["simple"] == "F5s" and u2["exact"] == "B0"
    bad = dict(fr, l4=fr["lr2"] + 0.4)
    ub = CA.compute_h5(bad, True, False, lambda *_: None)
    assert not ub["simp"]["F5s"]["pass"] and ub["simple"] == "B0" and ub["exact"] == "B0"


def test_h22_rule8_needs_f5s_flag_and_stops():
    fr = frame22()
    with pytest.raises(CA.SpecMismatch):
        CA.compute_h22(fr, None, True, False, lambda *_: None)
    a = CA.compute_h22(fr, False, True, False, lambda *_: None)
    assert a["simple"] != "HS22ss" and a["flags"]["f5s_pass"] is False   # F5s не прошёл — HS22ss не простая
    b = CA.compute_h22(dict(fr, xkc=fr["xk3"], p5s=fr["p5"]), True, True, False, lambda *_: None)
    assert b["simple"] == "HS22ss" and b["exact"] == "B0"                # все ряды равны HS22: потеря 0, точная — HS22

