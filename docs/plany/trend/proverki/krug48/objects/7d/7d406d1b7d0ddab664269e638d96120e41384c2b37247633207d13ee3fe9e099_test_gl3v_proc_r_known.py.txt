"""Р5-RPORT: процедура R (common/proc_r*.py) — известный ответ, вложение θ = 0, нулевая поправка, градиент, оператор S, правило блоков."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.common import proc_r_loss as PL


def make(n=1800, k=3, seed=0, beta=(1.0, -0.8), shape=30.0):
    rng = np.random.default_rng(seed)
    d = np.datetime64("2018-01-01") + np.arange(n)
    X = rng.normal(size=(n, k))
    lnf0 = -9.0 + 0.3 * np.sin(np.arange(n) / 50.0)
    gt = X[:, : len(beta)] @ np.asarray(beta, float) if beta else np.zeros(n)
    y = np.exp(lnf0 + gt) * rng.gamma(shape, 1.0 / shape, n)
    return PR.Panel(X, lnf0, y, d, d + 1), gt, d[700::50]


def test_fit_recovers_true_correction_known_answer():
    pn, _, _ = make(n=4000, seed=1)
    for mode in ("plain", "R"):
        c, m = PL.stats_of(pn.x0, np.arange(len(pn.y)), mode)
        th = PL.fit(pn.X, pn.lnf0, pn.y, 1e-9, c, m, mode)
        assert np.allclose(th, [1.0, -0.8, 0.0], atol=0.05), (mode, th)


def test_walk_recovers_true_correction_and_beats_core():
    pn, gt, refit = make()
    g, months = PR.walk(pn, refit, PR.Cfg())
    act = pn.d >= refit[0]
    assert all(mm["active"] for mm in months) and all(mm["lam"] > 0 for mm in months)
    assert np.corrcoef(g[act], gt[act])[0, 1] > 0.95
    assert PL.ell(pn.y[act], pn.lnf0[act] + g[act]).mean() < 0.9 * PL.ell(pn.y[act], pn.lnf0[act]).mean()


def test_null_correction_picks_theta_zero_and_core_is_bitwise():
    pn, _, refit = make(k=8, beta=(), seed=3)
    g, months = PR.walk(pn, refit, PR.Cfg())
    assert np.mean([mm["lam"] == 0.0 for mm in months]) >= 0.7
    zero = np.zeros(len(g), bool)
    for mm in months:
        if mm["lam"] == 0.0:
            zero |= (pn.d >= mm["D"]) & (pn.d < mm["D"] + np.timedelta64(50, "D"))
    assert zero.any() and (g[zero] == 0.0).all()
    assert ((pn.lnf0 + g)[zero] == pn.lnf0[zero]).all()          # ln F = ln F⁰ побитно


def test_inactive_before_min_pool_is_core_bitwise():
    pn, _, refit = make()
    g, months = PR.walk(pn, refit, PR.Cfg(min_pool=10 ** 9))
    assert not any(mm["active"] for mm in months) and (g == 0.0).all()


@pytest.mark.parametrize("mode", ["R", "plain", "Rm1"])
def test_gradient_matches_finite_difference_incl_tail(mode):
    pn, _, _ = make(n=300, seed=5, shape=3.0)
    T = np.arange(300)
    c, m = PL.stats_of(pn.x0, T, mode)
    c = c if mode == "plain" else 0.8 * c                          # часть точек уходит в линейный хвост
    lny, th = np.log(pn.y), np.array([0.3, -0.2, 0.1])
    f0, gr = PL.loss_grad(th, pn.X, pn.lnf0, lny, 0.01, c, m, mode)
    for j in range(3):
        e = np.zeros(3)
        e[j] = 1e-6
        num = (PL.loss_grad(th + e, pn.X, pn.lnf0, lny, 0.01, c, m, mode)[0] - PL.loss_grad(th - e, pn.X, pn.lnf0, lny, 0.01, c, m, mode)[0]) / 2e-6
        assert abs(num - gr[j]) < 1e-6


def test_clip_stats_known_answer():
    x0 = np.arange(1.0, 101.0)
    c, m = PL.clip_stats(x0, np.arange(100))
    assert c == pytest.approx(99.01) and m == pytest.approx((np.arange(1.0, 100.0).sum() + 99.01) / 100)
    assert PL.clip_stats(x0, np.arange(50))[0] == pytest.approx(np.quantile(np.arange(1.0, 51.0), 0.99))   # только по T


def test_operator_s_known_answer_and_property():
    hT = np.array([0.0, np.log(3.0)])
    out = PL.s_final(hT, np.array([-1.0, 0.5, 5.0]))
    assert np.allclose(out, np.array([0.0, 0.5, np.log(3.0)]) - np.log(2.0))
    assert np.mean(np.exp(PL.s_final(hT, hT))) == pytest.approx(1.0, abs=1e-14)


def test_decide_rule_known_answer():
    G = {0.1: [-1, -1, 1], 0.01: [-1, -1, -1], 0.001: [1, -1, -1]}
    assert PR.decide(G, "blocks") == (0.01, {0.1: 2, 0.01: 3, 0.001: 2})
    G2 = {0.1: [-1, 1, 1], 0.01: [1, -1, 1], 0.001: [1, 1, -1]}
    assert PR.decide(G2, "blocks")[0] == 0.0                         # «1 из 3» не допускается
    assert PR.decide({0.1: [-1] * 3, 0.01: [-1] * 3, 0.001: [-1] * 3}, "blocks")[0] == 0.1   # ничья — больший λ
    assert PR.decide({0.1: [0.0], 0.01: [0.0], 0.001: [0.0]}, "single")[0] == 0.0           # ничья с θ = 0 — θ = 0
    assert PR.decide({0.1: [-0.1], 0.01: [-0.1], 0.001: [0.2]}, "single")[0] == 0.1


def test_blocks_disjoint_and_ordered():
    pn, _, _ = make(n=1200)
    P = PR.closed_pool(pn.tp, pn.tp[1000])
    for T, V in PR.blocks(pn.tp, P, 3, 126):
        assert len(np.intersect1d(T, V)) == 0 and pn.tp[T].max() < pn.tp[V].min() and len(V) == 126
    assert PR.blocks(pn.tp, P, 3, 126)[-1][1][-1] == P[-1]
    assert (np.diff(pn.tp[P]) >= 0).all() and pn.tp[P].max() <= pn.tp[1000]


def test_panel_rejects_bad_input():
    pn, _, _ = make(n=50)
    with pytest.raises(ValueError):
        PR.Panel(pn.X, pn.lnf0, -pn.y, pn.d, pn.tp)
    with pytest.raises(ValueError):
        PR.Panel(pn.X, pn.lnf0, pn.y, pn.d, pn.d)
    with pytest.raises(ValueError):
        PR.Panel(pn.X[:10], pn.lnf0, pn.y, pn.d, pn.tp)
