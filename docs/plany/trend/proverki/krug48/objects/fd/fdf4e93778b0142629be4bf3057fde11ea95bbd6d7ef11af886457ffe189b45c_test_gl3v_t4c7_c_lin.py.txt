"""Р5-C7C: LIN (t4c7/lin.py) — градиент, известный ответ, границы w, свободные члены без штрафа, П1, П4, PIT, совместимость с proc_r."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.common import proc_r_loss as PL
from models_v2.gl3v.t4c7 import lin as LN
from models_v2.gl3v.t4c7 import s_op as SO

TH, W, A = np.array([0.30, -0.20]), 0.6, np.array([0.4, -0.3, 0.0])


def make(nt=3, n=1500, w=W, th=TH, seed=0, shape=40.0):
    rng = np.random.default_rng(seed)
    N = nt * n
    tk, d = np.repeat(np.arange(nt), n), np.tile(np.datetime64("2018-01-01") + np.arange(n), nt)
    ell, z = rng.normal(0, 0.3, N), rng.normal(size=(N, 2))
    base = -9.0 + 0.2 * tk + 0.3 * np.sin(np.arange(N) / 50.0)
    y = np.exp(base + A[tk] + w * ell + z @ th) * rng.gamma(shape, 1.0 / shape, N)
    X = z * np.array([1.0, 2.0]) * (1 + tk[:, None]) + 3.0 * tk[:, None]       # сырые единицы разные у бумаг
    return LN.Rows(tk, ell, X, base, y, d, d + 1), z


def test_gradient_matches_finite_differences_and_proc_r_single_ticker():
    rows, _ = make(nt=1, n=400, seed=1)
    Xs = LN.std_apply(LN.std_stats(rows.X, rows.tk), rows.X, rows.tk)
    cm = LN.ticker_cm(rows)
    lnm, lk = LN.row_stats(cm, rows.tk)
    p = np.random.default_rng(2).normal(0, 0.2, 4)
    args = (1, np.zeros(400, int), rows.ell, Xs, rows.base_ln, np.log(rows.y), lnm, lk, 0.05)
    f, g = LN.loss_grad(p, *args)
    num = np.array([(LN.loss_grad(p + e, *args)[0] - LN.loss_grad(p - e, *args)[0]) / 2e-6 for e in np.eye(4) * 1e-6])
    assert np.allclose(g, num, atol=1e-7)
    Z = np.column_stack([np.ones(400), rows.ell, Xs])
    f2, g2 = PL.loss_grad(p, Z, rows.base_ln, np.log(rows.y), 0.05, cm[0][0], cm[0][1], "R", np.array([0, 0, 1, 1.0]))
    assert np.isclose(f, f2, rtol=0, atol=1e-12) and np.allclose(g, g2, atol=1e-12)


def test_fit_recovers_true_w_theta_and_ticker_offsets():
    rows, _ = make(n=2500, seed=3)
    p = LN.LinDesign().fit(rows, 1e-9)
    assert p.ok and abs(p.w - W) < 0.04 and np.allclose(p.theta, TH, atol=0.03), (p.w, p.theta)
    assert np.ptp(p.a) < 0.05          # уровень бумаги уже в m_i: свободные члены остаются малой общей добавкой, не истинным a_i


@pytest.mark.parametrize("w_true,w_exp", [(1.8, 1.0), (-0.6, 0.0)])
def test_w_is_bounded_to_unit_interval(w_true, w_exp):
    rows, _ = make(n=1500, w=w_true, seed=4)
    assert LN.LinDesign().fit(rows, 1e-6).w == pytest.approx(w_exp, abs=1e-9)


def test_use_ell_false_fixes_w_at_zero():
    assert LN.LinDesign(use_ell=False).fit(make(seed=5)[0], 1e-6).w == 0.0


def test_penalty_touches_theta_only_not_a_nor_w():
    rows, _ = make(n=300, seed=6)
    Xs = LN.std_apply(LN.std_stats(rows.X, rows.tk), rows.X, rows.tk)
    lnm, lk = LN.row_stats(LN.ticker_cm(rows), rows.tk)
    idx = rows.tk.astype(int)
    f = lambda p, lam: LN.loss_grad(p, 3, idx, rows.ell, Xs, rows.base_ln, np.log(rows.y), lnm, lk, lam)  # noqa: E731
    th = np.array([0.3, -0.2])
    for a, w in ((np.zeros(3), 0.0), (np.array([5.0, -7.0, 2.0]), 0.9)):
        p = np.concatenate([a, [w], th])
        (f1, g1), (f0, g0) = f(p, 0.5), f(p, 0.0)
        assert np.isclose(f1 - f0, 0.5 * th @ th, atol=1e-12)                     # добавка = λ‖θ‖², от a и w не зависит
        assert np.allclose((g1 - g0)[:4], 0.0) and np.allclose((g1 - g0)[4:], 2 * 0.5 * th)
    big = LN.LinDesign().fit(rows, 1e3)
    assert np.abs(big.theta).max() < 0.01                                          # θ сжат


def test_zero_params_give_h_zero_a_one_and_f_equals_core_bitwise_p1():
    rows, _ = make(seed=7)
    des = LN.LinDesign()
    h = des.h(des.zero(rows.X.shape[1]), rows)
    assert h.tobytes() == np.zeros(len(h)).tobytes()
    lnA = SO.ln_a(h, rows.tk, h, rows.tk)
    assert lnA.tobytes() == np.zeros(len(h)).tobytes()
    assert (rows.base_ln + lnA).tobytes() == rows.base_ln.tobytes()


def test_a_shift_and_core_level_change_do_not_change_A_p4():
    rows, _ = make(n=1200, seed=8)
    des = LN.LinDesign()
    p = des.fit(rows, 1e-3)
    A0 = SO.ln_a(des.h(p, rows), rows.tk, des.h(p, rows), rows.tk)
    q = LN.LinParams(p.tks, p.a + np.array([0.7, -1.1, 0.3]), p.w, p.theta, p.std, p.cm)
    A1 = SO.ln_a(des.h(q, rows), rows.tk, des.h(q, rows), rows.tk)
    assert np.abs(A1 - A0).max() < 1e-12
    s = np.array([0.5, -0.2, 0.1])[rows.tk]                    # F⁰ → F⁰·e^s: подгонка и A не меняются (лемма REK2 3)
    r2 = LN.Rows(rows.tk, rows.ell, rows.X, rows.base_ln + s, rows.y)
    p2 = des.fit(r2, 1e-3)
    A2 = SO.ln_a(des.h(p2, r2), rows.tk, des.h(p2, r2), rows.tk)
    assert abs(p2.w - p.w) < 1e-5 and np.allclose(p2.theta, p.theta, atol=1e-5) and np.abs(A2 - A0).max() < 1e-5


def test_standardization_per_ticker_ddof1_clip_and_nan_to_zero():
    x0 = np.concatenate([np.linspace(-1, 1, 40), [np.nan, 1e4]])
    X = np.column_stack([np.concatenate([x0, [10.0, 30.0]]), np.concatenate([np.full(42, 5.0), [1.0, 1.0]])])
    tk = np.array([0] * 42 + [1, 1])
    st = LN.std_stats(X, tk)
    assert np.allclose(st[0][0][0], np.nanmean(x0)) and np.isclose(st[0][1][0], np.nanstd(x0, ddof=1))
    assert np.isclose(st[1][1][0], np.std([10.0, 30.0], ddof=1)) and st[0][1][1] == 1.0     # константный столбец: s := 1
    Z = LN.std_apply(st, X, tk)
    assert Z[40, 0] == 0.0 and Z[41, 0] == LN.CLIP and np.abs(Z).max() <= LN.CLIP
    with pytest.raises(ValueError):
        LN.std_apply(st, X[:1], np.array([9]))


def test_pit_corrupting_y_after_D_does_not_change_forecast_on_D(h=5):
    rows, _ = make(n=1200, seed=9)
    rows.tp = rows.d + h
    D = np.datetime64("2018-01-01") + 900
    P = PR.closed_pool(rows.tp, D)
    days = np.flatnonzero(rows.d >= D)
    des = LN.LinDesign()
    base = des.h(des.fit(rows.take(P), 1e-2), rows.take(days))
    bad = rows.take(np.arange(len(rows.y)))
    bad.y = np.where(rows.tp > D, rows.y * 7.0, rows.y)
    P2 = PR.closed_pool(bad.tp, D)
    assert np.array_equal(P, P2)
    assert des.h(des.fit(bad.take(P2), 1e-2), bad.take(days)).tobytes() == base.tobytes()


def test_unknown_ticker_in_predict_raises():
    rows, _ = make(n=500, seed=10)
    des = LN.LinDesign()
    p = des.fit(rows.take(np.flatnonzero(rows.tk < 2)), 1e-2)
    with pytest.raises(ValueError):
        des.h(p, rows)


def test_proc_r_fit_month_and_walk_work_on_lin_panel_and_are_pit():
    rows, _ = make(n=1500, w=0.8, th=np.array([0.5, -0.4]), seed=11)
    des = LN.LinDesign()
    Xs = LN.std_apply(LN.std_stats(rows.X, rows.tk), rows.X, rows.tk)
    r = LN.Rows(rows.tk, rows.ell, Xs, rows.base_ln, rows.y, rows.d, rows.tp)
    pn, cfg = LN.to_panel(r), LN.lin_cfg(3, 2, min_pool=630)
    D = np.datetime64("2018-01-01") + 1000
    P, days = PR.closed_pool(pn.tp, D), np.flatnonzero(pn.d >= D)
    res = PR.fit_month(pn, P, days, cfg)
    assert res["active"] and res["lam"] > 0 and np.all(np.sign(res["theta"][-2:]) == np.sign([0.5, -0.4]))
    assert float(PL.ell(pn.y[days], pn.lnf0[days] + res["g"]).mean()) < float(PL.ell(pn.y[days], pn.lnf0[days]).mean())
    y2 = np.where(pn.tp > D, pn.y * 5.0, pn.y)
    pn2 = PR.Panel(pn.X, pn.lnf0, y2, pn.d, pn.tp, pn.tk)
    assert PR.fit_month(pn2, PR.closed_pool(pn2.tp, D), days, cfg)["g"].tobytes() == res["g"].tobytes()
    g, months = PR.walk(pn, [D, D + 100], cfg)
    assert len(months) == 2 and np.isfinite(g).all() and des.zero().zero
