"""Р7-K11V, G2: известные ответы формул ступеней S1 (ASY½), S2 (DN) и контролей угла В1 — на синтетике, где правильный результат известен (`proverka.md` п. 5). Боевых данных не читает."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c11v import calc11 as CA, form11 as FO, kadr11 as K
from models_v2.gl3v.t4c9 import stupeni as ST
from tests.gl3v_t4c11v_helpers import bits, make_frame


@pytest.fixture(scope="module")
def fr():
    return make_frame(nt=6, seed=5, w=0.4)


def test_l5_zero_gives_m22_bitwise_for_asy_and_dn(fr):
    z = {**fr, "p5": fr["m22"].copy(), "l5": np.zeros(len(fr["m22"]))}
    z["b0"] = ST.hs22({"b0": z["m22"], "p5": z["p5"]})
    assert np.array_equal(bits(FO.asy(z["m22"], z["l5"])), bits(z["m22"]))
    assert np.allclose(FO.dn(z)[0], z["m22"], atol=1e-15)                      # κ·0 = 0 на любых κ, 2017 ≡ HS22 ≡ M22
    assert np.allclose(z["b0"], z["m22"], atol=1e-15)


def test_equal_kappas_third_give_hs22_to_1e12(fr):
    out = FO.asy(fr["m22"], fr["l5"], kp=1 / 3, kn=1 / 3)
    assert np.abs(out - fr["b0"]).max() < 1e-12


def test_kappa_year_fixed_third_gives_hs22(fr):
    out, sn = FO.walk_kappa(fr, fr["yb"], fr["close"], fr["l5"], cap=(1 / 3, 1 / 3))
    assert np.abs(out - fr["b0"]).max() < 1e-12
    assert np.allclose(sn["kappa"].dropna(), 1 / 3)


def test_asy_formula_known_values():
    m, l = np.array([-8.0, -8.0, -8.0]), np.array([0.6, -0.6, 0.0])
    assert np.allclose(FO.asy(m, l), [-8.0 + 0.3, -8.0 - 0.2, -8.0])


def test_2017_without_pool_is_hs22_and_snapshot_marks_it(fr):
    out, sn = FO.dn(fr)
    r17 = (fr["d"] < np.datetime64("2018-01-01"))
    assert np.array_equal(bits(out[r17]), bits(fr["b0"][r17]))
    assert sn.loc[sn["year"] == 2017, "n_pool"].iloc[0] == 0 and np.isnan(sn.loc[sn["year"] == 2017, "kappa"].iloc[0])
    assert (sn.loc[sn["year"] > 2017, "n_pool"] > 0).all()


def test_kappa_recovers_true_weight_on_synthetic():
    """ȳ = exp(ln M22 + 0,4·ℓ5 + шум): оценка κ — в [0,35; 0,45] (известный ответ): прямая подгонка и кадр с устойчивым сигналом."""
    n = 6000
    rng = np.random.default_rng(4)
    l5, off, tk = rng.normal(size=n), np.full(n, -8.0), np.arange(n) % 17
    assert 0.35 <= FO.fit_kappa(np.exp(off + 0.4 * l5 + rng.normal(0, 0.25, n)), off, l5, tk) <= 0.45
    f = make_frame(nt=17, seed=11, w=0.4, noise=0.25)
    ok = np.isfinite(f["yb"]) & ~np.isnat(f["close"])
    k = FO.fit_kappa(f["yb"][ok], f["m22"][ok], f["l5"][ok], f["tk"][ok])
    assert 0.3 <= k <= 0.5, k


def test_kappa_respects_bounds_and_zero_start():
    n = 400
    rng = np.random.default_rng(1)
    l5 = rng.normal(size=n)
    tk = np.arange(n) % 4
    off = np.full(n, -8.0)
    up = FO.fit_kappa(np.exp(off + 3.0 * l5), off, l5, tk)                    # истина 3 — выше границы
    dn = FO.fit_kappa(np.exp(off - 2.0 * l5), off, l5, tk)                    # истина −2 — ниже границы
    assert up == pytest.approx(1.0, abs=1e-9) and dn == pytest.approx(0.0, abs=1e-9)


def test_pool_is_closed_by_t_plus_10_not_by_t_plus(fr):
    """Пара входит в пул года Y, если дата строки t⁺ + 10 < 1.1.Y: пары с t⁺ в последние 10 сессий года Y − 1 в пул Y не попадают."""
    _, sn = FO.dn(fr)
    n18 = sn.loc[sn["year"] == 2018, "n_pool"].iloc[0]
    pool_tp = (fr["tp"] < np.datetime64("2018-01-01")) & np.isfinite(fr["yb"]) & np.isfinite(fr["l5"])
    pool_cl = (fr["close"] < np.datetime64("2018-01-01")) & np.isfinite(fr["yb"]) & np.isfinite(fr["l5"])
    assert n18 == pool_cl.sum() < pool_tp.sum()


def test_asyp_shift_252_without_wraparound(fr):
    p = FO.asyp(fr)
    l5p = FO.shifted_l5(fr)
    for t in np.unique(fr["tk"]):
        i = np.flatnonzero(fr["tk"] == t)
        i = i[np.argsort(fr["d"][i])]
        assert np.isnan(l5p[i[:252]]).all() and np.array_equal(bits(p[i[:252]]), bits(fr["b0"][i[:252]]))       # первые 252 строки — HS22, не конец ряда
        assert np.allclose(l5p[i[252:]], fr["p5"][i[:-252]] - fr["m22"][i[252:]])


def test_asyl_uses_only_rows_before_d_and_min_60(fr):
    lv = FO.asyl(fr)
    i = np.flatnonzero(fr["tk"] == 0)
    i = i[np.argsort(fr["d"][i])]
    pos = np.maximum(fr["l5"], 0.0)
    off = (lv - fr["b0"])[i] / (FO.KP - FO.KN)
    assert np.allclose(off[:60], 0.0)                                            # меньше 60 прошлых строк — 0
    want = pd.Series(pos[i]).shift(1).rolling(252, min_periods=60).mean().fillna(0.0).to_numpy()
    assert np.allclose(off, want)
    fut = fr["l5"].copy()
    fut[i[300]] += 5.0                                                           # значение строки 300 не меняет ряд на строках ≤ 300
    f2 = {**fr, "l5": fut}
    assert np.array_equal(bits(FO.asyl(f2)[i[:301]]), bits(lv[i[:301]]))


def test_asys_known_weight_from_pool_share(fr):
    out = FO.asys(fr)
    Y = 2019
    pool = fr["tp"] < np.datetime64(f"{Y}-01-01")
    kb = 1 / 3 + (1 / 6) * np.mean(fr["l5"][pool] > 0)
    rows = (fr["d"] >= np.datetime64(f"{Y}-01-01")) & (fr["d"] < np.datetime64(f"{Y + 1}-01-01"))
    assert np.allclose(out[rows], (fr["m22"] + kb * fr["l5"])[rows])
    r17 = fr["d"] < np.datetime64("2018-01-01")
    assert np.array_equal(bits(out[r17]), bits(fr["b0"][r17]))


def test_c1k_replaces_p5_by_pool_mean_and_has_no_pool_in_2017(fr):
    out = FO.c1k(fr)
    Y, t = 2019, 2
    pool = (fr["tp"] < np.datetime64(f"{Y}-01-01")) & (fr["tk"] == t)
    mu = fr["p5"][pool].mean()
    r = (fr["d"] >= np.datetime64(f"{Y}-01-01")) & (fr["d"] < np.datetime64(f"{Y + 1}-01-01")) & (fr["tk"] == t)
    assert np.allclose(out[r], FO.asy(fr["m22"][r], mu - fr["m22"][r]))
    r17 = fr["d"] < np.datetime64("2018-01-01")
    assert np.array_equal(bits(out[r17]), bits(fr["b0"][r17]))


def test_weights_normalised_and_equal_per_ticker():
    w = FO.weights(np.array([0, 0, 0, 0, 1, 1]))
    assert w.sum() == pytest.approx(1.0) and w[0] * 4 == pytest.approx(w[4] * 2)


def test_cleaned_target_known_window_and_close():
    pan = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=40), "ticker": "A", "rv": np.arange(1.0, 41.0)})
    key = pd.DataFrame({"tp": [pan["date"].iloc[15], pan["date"].iloc[3], pan["date"].iloc[35]], "ticker": "A"})
    yb, cl = K.cleaned_target(pan, key)
    assert yb[0] == pytest.approx(np.mean(np.arange(6.0, 27.0)))                # строки 5..25 (значения 6…26)
    assert yb[1] == pytest.approx(np.mean(np.arange(1.0, 15.0)))               # слева обрезано: окно 0..13, ≥ 11 значений
    assert cl[0] == np.datetime64(pan["date"].iloc[25]) and np.isnat(cl[2])    # справа нет строки t⁺ + 10
    assert np.isnan(yb[2]) or yb[2] > 0


def test_chain_and_series_use_given_l5(fr):
    z = np.zeros(len(fr["l5"]))
    assert np.array_equal(bits(FO.chain(fr, "ASY", z)), bits(fr["m22"]))
    ser, sn = FO.series(fr)
    assert set(ser) == {"B0", "M22", "ASY", "ASYL", "ASYp", "ASYs", "DN", "DN0", "DNp", "C1k"} and set(sn) == {"DN", "DN0", "DNp"}
    with pytest.raises(ValueError):
        FO.chain(fr, "XX", z)


def test_calc_compute_rule_f_is_hs22_when_nothing_passes():
    f = make_frame(nt=17, seed=2, w=0.0, info=0.0)                              # p5 ≡ m22: информации нет
    u = CA.compute(f, strict=False, with_c2=False)
    assert u["f_name"] == "B0" and not u["accepted"] and np.array_equal(bits(u["series"]["F"]), bits(u["series"]["B0"]))
    assert not any(r["pass"] for r in u["rows"].values())
    assert set(u["marks"]) == {"asy_vs_asys", "asy_vs_asyl", "dn_vs_dn0"}
    assert "C2k" not in CA.record_values(u) and {"B0", "ASY", "DN", "F", "C1k"} <= set(CA.record_values(u))


def test_days_roundtrip_nat():
    a = np.array(["2020-03-02", "NaT", "2021-12-30"], "datetime64[ns]")
    assert np.array_equal(CA.days_to_dt(CA.dt_to_days(a)), a, equal_nan=True) or (np.isnat(CA.days_to_dt(CA.dt_to_days(a))) == np.isnat(a)).all()
    assert (CA.days_to_dt(CA.dt_to_days(a))[[0, 2]] == a[[0, 2]]).all()
