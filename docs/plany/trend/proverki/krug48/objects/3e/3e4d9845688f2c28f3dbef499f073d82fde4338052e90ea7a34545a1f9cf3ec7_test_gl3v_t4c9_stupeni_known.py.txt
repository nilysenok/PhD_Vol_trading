"""Р7-K9, K9-1: ступени цикла 9 — известный ответ на синтетике и мутанты карточек (HG1, F5c, HS22 и контроли). Боевых файлов не читает."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c9 import stupeni as ST
from tests.gl3v_t4c9_helpers import make_frame


def tiny(nt=3, n=400, seed=0):
    rng = np.random.default_rng(seed)
    d = np.tile(pd.bdate_range("2017-01-02", periods=n).to_numpy("datetime64[ns]"), nt)
    tk = np.repeat(np.arange(nt), n)
    return tk, d, rng


def test_shifted_fill_first_k_and_no_wraparound():
    tk, d, _ = tiny(2, 10)
    x = np.arange(20, dtype=float)
    s = ST.shifted(x, tk, d, k=3, fill=-1.0)
    assert (s[:3] == -1).all() and (s[10:13] == -1).all()                    # первые k сессий каждой бумаги
    assert np.array_equal(s[3:10], x[0:7]) and np.array_equal(s[13:20], x[10:17])
    assert not np.array_equal(s, np.roll(x, 3))                              # мутант np.roll: хвост бумаги попал бы в начало


def test_shifted_251_is_not_252():
    tk, d, _ = tiny(1, 400)
    x = np.arange(400, dtype=float)
    assert ST.shifted(x, tk, d)[252] == 0 and ST.shifted(x, tk, d, k=251)[252] == 1


def test_lev_mean_pit_excludes_row_d_and_future_and_y():
    tk, d, rng = tiny(1, 500)
    diff = rng.normal(0, 1, 500)
    m = ST.lev_mean(diff, tk, d)
    assert (m[:60] == 0).all() and m[60] != 0                                # минимум 60 прошлых строк
    j = 300
    assert m[j] == pytest.approx(diff[max(0, j - 252):j].mean())             # окно — 252 строки строго до d
    diff2 = diff.copy()
    diff2[j:] += 5.0                                                         # будущее и сама строка d не меняют m̄ строки d
    assert ST.lev_mean(diff2, tk, d)[j] == m[j]
    assert ST.lev_mean(diff2, tk, d)[j + 1] != m[j + 1]


def test_f5c_and_algebra_and_known_answers():
    fr = make_frame(5, nt=4, hh_info=0.5)
    b0, hh, p1 = fr["b0"], fr["hh"], fr["p1"]
    assert np.allclose(ST.f5c(b0, hh), (2 * b0 + hh) / 3, atol=0)
    assert np.allclose(ST.f5c(b0, hh), ST.a1(fr) + ST.a2(fr) - b0, atol=1e-12)          # F5c = A1 + A2 − P5½
    same = {**fr, "hh": b0.copy()}
    assert np.allclose(ST.f5c(b0, same["hh"]), b0, atol=1e-14, rtol=0)                  # HH½ ≡ P5½ ⇒ F5c ≡ P5½
    assert np.array_equal(ST.f5cl(same), b0)
    pl = ST.f5cp(fr)                                                                      # плацебо: первые 252 строки бумаги ≡ P5½
    for i in ST.order_of(fr["tk"], fr["d"]):
        assert np.allclose(pl[i[:252]], b0[i[:252]], atol=1e-14, rtol=0)
    assert np.allclose(ST.hs22({**fr, "p5": b0}), b0, atol=1e-15)                        # P5½ ≡ M22 ⇒ HS22 ≡ M22
    assert (ST.hs22l({**fr, "p5": b0}) == b0).all()
    _ = p1


def test_hs22p_first_252_rows_equal_m22_and_shift_by_row_of_ticker():
    fr = make_frame(22, nt=3)
    fr["p5"] = fr["b0"] + 0.3
    p = ST.hs22p(fr)
    for i in ST.order_of(fr["tk"], fr["d"]):
        assert np.allclose(p[i[:252]], fr["b0"][i[:252]], atol=1e-14, rtol=0)
        assert np.allclose(p[i[252:]], (2 * fr["b0"][i[252:]] + fr["p5"][i[:-252]]) / 3)


def test_class_level_known_answer_class2_shifted_by_03():
    """Класс 2 имеет y в e^0,3 раза больше: после 252 закрытых дат и при классе ≥ 150 пар поправка (ū_c − ū) = u_c − ū."""
    fr = make_frame(1, nt=17, seed=5, holidays=pd.bdate_range("2017-03-01", "2021-12-30")[::9])
    cls = fr["cls"]
    assert (cls == 2).sum() > 150 and (cls == 1).sum() > 150
    y = fr["y"] * np.where(cls == 2, np.exp(0.3), 1.0)
    lcs, lca = ST.class_level(fr["tk"], fr["d"], fr["tp"], y, fr["b0"], cls)
    late = fr["d"] >= np.datetime64("2021-06-01")
    adj = (lcs - lca)[late & (cls == 2)]
    assert adj.mean() > 0.25                                                  # поправка → 0,3 (минус общий уровень)
    flat_u = ST.class_level(fr["tk"], fr["d"], fr["tp"], fr["y"] * 0 + np.exp(fr["b0"] + 0.2), fr["b0"], cls)
    assert np.allclose(flat_u[0] - flat_u[1], 0, atol=1e-9)                   # одинаковые ū_c ⇒ HG1 ≡ HH½


def test_class_level_first_252_dates_zero_and_small_class_gets_common():
    fr = make_frame(1, nt=3, seed=2)
    lcs, lca = ST.class_level(fr["tk"], fr["d"], fr["tp"], fr["y"], fr["b0"], fr["cls"])
    early = fr["d"] < np.datetime64("2018-01-01")                              # пул месяца — пары с t⁺ < начала месяца: до 252 дат — 0
    assert (lcs[early] == 0).all() and (lca[early] == 0).all()               # первые 252 закрытые даты ≡ HH½
    cls = np.zeros(len(fr["y"]), int)
    cls[::2000] = 2                                                          # класс 2 — меньше 150 пар ⇒ общий ū
    lcs, lca = ST.class_level(fr["tk"], fr["d"], fr["tp"], fr["y"], fr["b0"], cls)
    assert np.allclose(lcs[cls == 2], lca[cls == 2])


def test_class_level_pit_future_pairs_do_not_change_month():
    """Мутант О5: пул t⁺ ≤ D / «закрыто + 1» / вся выборка. Меняем y пар с t⁺ ≥ начала месяца D — уровни месяца D не меняются."""
    fr = make_frame(1, nt=5, seed=7)
    lcs0, lca0 = ST.class_level(fr["tk"], fr["d"], fr["tp"], fr["y"], fr["b0"], fr["cls"])
    D = np.datetime64("2019-06-01")
    y2 = np.where(fr["tp"] >= D, fr["y"] * 3.0, fr["y"])
    lcs1, lca1 = ST.class_level(fr["tk"], fr["d"], fr["tp"], y2, fr["b0"], fr["cls"])
    m = (fr["d"].astype("datetime64[M]") == D.astype("datetime64[M]"))
    assert m.any() and np.array_equal(lcs0[m], lcs1[m]) and np.array_equal(lca0[m], lca1[m])
    later = fr["d"] >= np.datetime64("2019-08-01")
    assert not np.array_equal(lca0[later], lca1[later])                      # а следующие месяцы уже видят новые пары


def test_hg1_placebo_does_not_beat_hg1_when_class_matters():
    fr = make_frame(1, nt=17, seed=11, edge=0.4, holidays=pd.bdate_range("2017-03-01", "2021-12-30")[::9])
    m = lambda v: ST.m17_of(fr["tk"], fr["y"], v)  # noqa: E731
    assert m(ST.hg1(fr)) < m(fr["b0"]) and m(ST.hg1p(fr)) > m(ST.hg1(fr))   # привязка к календарю — вклад; плацебо его не даёт


def test_pit_state_sigma_future_does_not_change_past_states():
    fr = make_frame(5, nt=3, seed=4)
    st0, l0 = ST.pit_state_sigma(fr["tk"], fr["d"], fr["tp"], fr["y"])
    D = np.datetime64("2020-01-02")
    y2 = np.where(fr["d"] >= D, fr["y"] * 5.0, fr["y"])
    st1, l1 = ST.pit_state_sigma(fr["tk"], fr["d"], fr["tp"], y2)
    past = fr["tp"] < D
    assert np.array_equal(st0[past & (fr["d"] < D)], st1[past & (fr["d"] < D)])
    assert set(np.unique(st0)) <= {0, 1, 2} and (st0[:5] == 1).all()          # до накопления истории — средний терциль


def test_m17_of_equal_weights_by_ticker():
    tk = np.array([0, 0, 0, 1])
    y = np.array([1.0, 1.0, 1.0, 1.0])
    lnf = np.array([0.0, 0.0, 0.0, np.log(2.0)])                              # QLIKE: у бумаги 0 — 0; у бумаги 1 — 0,5 − ln 0,5 − 1
    assert ST.m17_of(tk, y, lnf) == pytest.approx(0.5 * (0.5 + np.log(2) - 1))
