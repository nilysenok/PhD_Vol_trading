"""Р5-C7C: GBM поверх LIN (t4c7/gbm.py) — цель ρ_κ, init_score, П2, детерминизм, известный ответ, PIT, GBMp-вход."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.common import proc_r_loss as PL
from models_v2.gl3v.t4c7 import gbm as GB
from models_v2.gl3v.t4c7 import lin as LN
from models_v2.gl3v.t4c7 import s_op as SO


def make(nt=3, n=2000, seed=0, amp=0.35, shape=60.0):
    """Истина: линейная часть мала, главное — взаимодействие ℓ·z1 (линейно невидимо)."""
    rng = np.random.default_rng(seed)
    N = nt * n
    tk = np.repeat(np.arange(nt), n)
    ell, z = rng.normal(0, 0.5, N), rng.normal(size=(N, 2))
    base = -9.0 + 0.2 * tk
    g = amp * np.sign(ell * z[:, 0])
    y = np.exp(base + 0.05 * z[:, 1] + g) * rng.gamma(shape, 1.0 / shape, N)
    return LN.Rows(tk, ell, z * 2.0 + 1.0, base, y), g


def fitted(rows, trees):
    des = GB.GbmDesign()
    return des, des.fit(rows, trees, des.lin.fit(rows, 1e-2))


def test_grad_hess_match_numeric_derivatives_of_rho_kappa():
    kap = 3.0
    v = np.array([-2.0, -0.3, 0.5, 1.0, 1.09, 1.2, 3.0])           # ln κ = 1.0986
    lk = np.log(kap)
    rho = lambda s: PL.rho(s, kap)  # noqa: E731
    g, h = GB.grad_hess(v, np.full(len(v), lk))
    e = 1e-6                                                          # ds = −dv: градиент по s = −dρ/dv
    assert np.allclose(g, -(rho(v + e) - rho(v - e)) / (2 * e), atol=1e-6)
    body = v <= lk
    assert np.allclose(h[body], np.maximum(np.exp(v[body]), GB.HESS_FLOOR))
    assert (h[~body] == GB.HESS_FLOOR).all()                          # выше излома гессиан = пол 1e-3
    assert np.allclose(g[~body], -(kap - 1.0))                        # наклон хвоста κ − 1


def test_objective_sees_init_score_and_uses_b_i_only_in_training(monkeypatch):
    rows, _ = make(n=1200, seed=1)
    seen = []
    real = GB.grad_hess
    monkeypatch.setattr(GB, "grad_hess", lambda v, lk: (seen.append(v.copy()), real(v, lk))[1])
    des = GB.GbmDesign()
    lp = des.lin.fit(rows, 1e-2)
    gp = des.fit(rows, 50, lp)
    f_lin = rows.base_ln + des.lin.h(lp, rows)
    b = np.array([gp.b[u] for u in rows.tk])
    lnm, _ = LN.row_stats(LN.ticker_cm(rows), rows.tk)
    assert np.allclose(seen[0], np.log(rows.y) - f_lin - b - lnm, atol=1e-10)            # первый вызов: preds = init (ln F⁰ + h_LIN + b_i)
    assert all(abs(np.mean(rows.y[rows.tk == u] * np.exp(-f_lin[rows.tk == u]) / np.exp(gp.b[u])) - 1) < 1e-12 for u in gp.b)
    assert des.h(gp, rows).tobytes() != (des.lin.h(lp, rows) + b).tobytes()               # b_i в прогноз не входит


def test_zero_trees_equal_lin_bitwise_p2_and_zero_design_is_core():
    rows, _ = make(n=800, seed=2)
    des = GB.GbmDesign()
    lp = des.lin.fit(rows, 1e-2)
    gp = des.fit(rows, 0, lp)
    assert des.h(gp, rows).tobytes() == des.lin.h(lp, rows).tobytes()
    z = des.zero()
    assert des.h(z, rows).tobytes() == np.zeros(len(rows.tk)).tobytes()
    assert SO.ln_a(des.h(z, rows), rows.tk, des.h(z, rows), rows.tk).tobytes() == np.zeros(len(rows.tk)).tobytes()


def test_two_fits_are_bitwise_identical_deterministic():
    rows, _ = make(n=1200, seed=3)
    des = GB.GbmDesign()
    lp = des.lin.fit(rows, 1e-2)
    h1, h2 = (des.h(des.fit(rows, 100, lp), rows) for _ in range(2))
    assert h1.tobytes() == h2.tobytes()
    assert GB.PARAMS["num_threads"] == 2 and GB.PARAMS["deterministic"] and GB.PARAMS["force_row_wise"] and GB.PARAMS["seed"] == 42


def test_trees_learn_known_nonlinear_interaction_and_lin_cannot():
    rows, g = make(n=2500, seed=4)
    te = np.arange(len(g)) % 5 == 0
    des, gp = fitted(rows.take(np.flatnonzero(~te)), 200)
    hl, hg = des.lin.h(gp.lin, rows.take(np.flatnonzero(te))), des.h(gp, rows.take(np.flatnonzero(te)))
    c_lin, c_gbm = np.corrcoef(hl, g[te])[0, 1], np.corrcoef(hg, g[te])[0, 1]
    assert c_gbm > 0.6 and c_lin < 0.2, (c_lin, c_gbm)
    tk = rows.tk[te]
    q = lambda h: float(PL.ell(rows.y[te], rows.base_ln[te] + SO.ln_a(h, tk, h, tk)).mean())  # noqa: E731
    assert q(hg) < q(hl)                                                                      # QLIKE после S лучше LIN


def test_more_trees_fit_training_loss_better():
    rows, _ = make(n=1500, seed=5)
    des = GB.GbmDesign()
    lp = des.lin.fit(rows, 1e-2)
    q = [float(PL.ell(rows.y, rows.base_ln + des.h(des.fit(rows, k, lp), rows)).mean()) for k in (0, 50, 200)]
    assert q[0] > q[1] > q[2], q


def test_pit_other_rows_do_not_change_fit_and_b_i_only_from_given_rows():
    rows, _ = make(n=1500, seed=6)
    des = GB.GbmDesign()
    T, V = np.arange(0, 3600), np.arange(3600, 4500)
    a = rows.take(T)
    lp = des.lin.fit(a, 1e-2)
    base = des.h(des.fit(a, 50, lp), rows.take(V))
    bad = rows.take(np.arange(len(rows.y)))
    bad.y[V] *= 9.0                                                                    # порча y вне T
    assert des.h(des.fit(bad.take(T), 50, des.lin.fit(bad.take(T), 1e-2)), bad.take(V)).tobytes() == base.tobytes()
    full = rows.take(np.arange(4500))                                                   # мутант 16: T ∪ V в подгонке — результат другой
    assert des.h(des.fit(full, 50, des.lin.fit(full, 1e-2)), rows.take(V)).tobytes() != base.tobytes()


def test_gbmp_trees_see_shifted_inputs_lin_part_unchanged():
    rows, _ = make(n=1500, seed=7)
    sh = LN.Rows(rows.tk, np.roll(rows.ell, 252), np.roll(rows.X, 252, 0), rows.base_ln, rows.y)        # сдвиг — только в тесте
    des = GB.GbmDesign()
    lp = des.lin.fit(rows, 1e-2)
    gp = des.fit(rows, 100, lp, rows_tree=sh)
    h_main, h_p = des.h(gp, rows, rows_tree=sh), des.h(gp, rows)
    assert h_main.tobytes() != h_p.tobytes()                                               # деревья читают именно rows_tree
    g_sh = h_main - des.lin.h(lp, rows)
    assert abs(np.corrcoef(g_sh, make(n=1500, seed=7)[1])[0, 1]) < 0.15                    # сдвинутые входы не восстанавливают связь с текущим днём


def test_unknown_ticker_and_bad_y_rejected():
    rows, _ = make(n=500, seed=8)
    des, gp = fitted(rows.take(np.flatnonzero(rows.tk < 2)), 50)
    with pytest.raises(ValueError):
        des.h(gp, rows)
    bad = rows.take(np.arange(len(rows.y)))
    bad.y[0] = -1.0
    with pytest.raises(ValueError):
        des.fit(bad, 50, des.lin.fit(rows, 1e-2))
