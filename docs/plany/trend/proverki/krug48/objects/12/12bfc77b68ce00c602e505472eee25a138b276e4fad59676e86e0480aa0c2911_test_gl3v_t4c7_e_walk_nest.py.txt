"""Р5-C7E: вложение ANC ⊂ LIN ⊂ GBM и право отказа (П1, П2) на проходе `t4c7/walk.py`."""
from __future__ import annotations

import numpy as np

import t4c7_e_synth as H
from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.t4c7 import lin as LN
from models_v2.gl3v.t4c7 import walk as W


def test_anc_with_w_zero_is_the_core_bitwise():
    rows, _ = H.panel(w=0.5, th=(0.3,), seed=6)
    D = H.last_month_starts(rows)[0]
    P = np.flatnonzero(rows.tp < D)
    r0 = LN.Rows(rows.tk, rows.ell, rows.X[:, :0], rows.base_ln, rows.y, rows.d, rows.tp).take(P)
    lin = LN.LinDesign(use_ell=False)
    par = lin.fit(r0, 0.0)
    assert par.w == 0.0                                                      # w зажат границей (0, 0); h = a_i, S снимает a_i точно
    par = LN.LinParams(par.tks, np.array([0.7, -0.4, 0.1]), 0.0, par.theta, par.std, par.cm)   # свободные члены бумаг — любые: A всё равно ≡ 1
    assert np.array_equal(W._ln_a(lin, par, r0, r0)[0], np.zeros(len(P)))
    lna, sn = W.walk(rows, W.Variant("anc0", "anc", use_ell=False))
    assert any(s.active for s in sn) and np.array_equal(lna, np.zeros(len(lna)))


def test_lin_with_theta_zero_is_anc_bitwise_and_in_the_limit():
    rows, _ = H.panel(w=0.5, th=(0.3, -0.2), seed=6)
    D = H.last_month_starts(rows)[0]
    P = np.flatnonzero(rows.tp < D)
    rT, days = rows.take(P), rows.take(H.month_days(rows, D))
    k = rows.X.shape[1]
    r0t, r0d = (LN.Rows(r.tk, r.ell, r.X[:, :0], r.base_ln, r.y) for r in (rT, days))
    anc = LN.LinDesign()
    pa = anc.fit(r0t, 0.0)
    pl = LN.LinParams(pa.tks, pa.a, pa.w, np.zeros(k), LN.std_stats(rT.X, rT.tk), pa.cm)
    assert pa.w > 0.2
    assert np.array_equal(W._ln_a(anc, pl, rT, days)[0], W._ln_a(anc, pa, r0t, r0d)[0])
    assert np.abs(W._ln_a(anc, pl, rT, days)[0]).max() > 0.05                  # не тривиальный нуль: ℓ входит с w > 0


def test_anc_does_not_see_information_blocks():
    rows, _ = H.panel(w=0.5, th=(0.3, -0.2), seed=6)
    junk = H.mod(rows, np.ones(len(rows.y), bool), X=lambda x: x * 0 + 5.0)
    ref = H.last_month_starts(rows, 3)
    a, b = W.walk(rows, W.Variant("anc", "anc"), refit=ref), W.walk(junk, W.Variant("anc", "anc"), refit=ref)
    assert np.array_equal(a[0], b[0]) and np.abs(a[0]).max() > 0.05


def test_gbm_with_zero_trees_is_lin_bitwise():
    rows, _ = H.panel(w=0.5, th=(0.3, -0.2), seed=6)
    ref = H.last_month_starts(rows, 3)
    a, sa = W.walk(rows, W.Variant("lin", "lin"), refit=ref)
    b, sb = W.walk(rows, W.Variant("gbm", "gbm"), W.RSpec(trees=()), refit=ref)
    assert np.array_equal(a, b) and np.abs(a).max() > 0.05
    assert all(x.point == y.point[0] and y.point[1] == 0 for x, y in zip(sa, sb))


def test_noise_refusal_gives_exact_zero_and_no_refusal_mutant_is_caught(monkeypatch):
    rows, _ = H.panel(n=520, seed=2, extra_x=2)
    lna, sn = W.walk(rows, W.Variant("lin", "lin"))
    off = [s for s in sn if s.active and s.point is None]
    assert off and all(s.won == 0 for s in off)
    days = [H.month_days(rows, s.D) for s in off]
    assert all(np.array_equal(lna[d], np.zeros(len(d))) for d in days)         # П1: θ = 0 ⇒ F = F⁰ побитно
    orig = PR.decide
    monkeypatch.setattr(PR, "decide", lambda G, rule, k, lams: ((orig(G, rule, k, lams)[0] or lams[-1]), orig(G, rule, k, lams)[1]))
    lna2, _ = W.walk(rows, W.Variant("lin", "lin"))
    assert any(np.abs(lna2[d]).max() > 0 for d in days)                        # мутант «θ = 0 нет в сетке» виден


def test_months_before_min_pool_are_the_core():
    rows, _ = H.panel(n=520, w=0.5, th=(0.3,), seed=6)
    lna, sn = W.walk(rows, W.Variant("lin", "lin"))
    off = [s for s in sn if not s.active]
    assert off and all(s.n_dates < 252 and s.point is None for s in off)
    assert all(np.array_equal(lna[H.month_days(rows, s.D)], np.zeros(len(H.month_days(rows, s.D)))) for s in off)
    first = next(s for s in sn if s.active)
    assert first.n_dates >= 252
