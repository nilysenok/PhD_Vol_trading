"""Р5-C7E: известный ответ на проходе `t4c7/walk.py` — LIN, GBM, снимок RFit, подача кадров (GBMp, GBM.nr), детерминизм."""
from __future__ import annotations

import json

import numpy as np

import t4c7_e_synth as H
from models_v2.gl3v.t4c7 import walk as W


def gbm_panel():
    return H.panel(nt=4, n=1100, h=1, w=0.0, th=(0.0,), amp=0.35, shape=60.0, extra_x=2, seed=1)


def q_after(rows, lna, since):
    m = rows.d >= since
    return W.m17(rows.y[m], rows.base_ln[m] + lna[m], rows.tk[m])


def test_lin_recovers_true_correction_and_beats_the_core_out_of_sample():
    rows, g = H.panel(nt=3, n=620, h=1, w=0.6, th=(0.35, -0.25), seed=11)
    ref = H.last_month_starts(rows, 4)
    lna, sn = W.walk(rows, W.Variant("lin", "lin"), refit=ref)
    assert all(s.active and s.point is not None and s.won >= 2 for s in sn)
    m = rows.d >= ref[0]
    gc = np.concatenate([g[m & (rows.tk == u)] - g[m & (rows.tk == u)].mean() for u in range(3)])
    ac = np.concatenate([lna[m & (rows.tk == u)] - lna[m & (rows.tk == u)].mean() for u in range(3)])
    assert np.corrcoef(gc, ac)[0, 1] > 0.8
    assert q_after(rows, lna, ref[0]) < W.m17(rows.y[m], rows.base_ln[m], rows.tk[m]) - 0.01
    th = np.array(sn[-1].params["theta"])
    assert abs(sn[-1].params["w"] - 0.6) < 0.25 and th[0] > 0 > th[1]


def test_gbm_takes_the_interaction_that_lin_cannot():
    rows, _ = gbm_panel()
    ref = H.last_month_starts(rows, 2)
    la, sl = W.walk(rows, W.Variant("lin", "lin"), refit=ref)
    ga, sg = W.walk(rows, W.Variant("gbm", "gbm"), refit=ref)
    assert all(s.point is None for s in sl) and all(s.point is not None and s.point[1] > 0 for s in sg)
    assert q_after(rows, ga, ref[0]) < q_after(rows, la, ref[0]) - 0.01


def test_gbm_gets_tree_inputs_from_the_caller_and_gbmp_sees_only_them():
    rows, _ = gbm_panel()
    ref = H.last_month_starts(rows, 1)
    var = W.Variant("gbm", "gbm")
    base = W.walk(rows, var, refit=ref)[0]
    same = W.walk(rows, var, tree=rows, refit=ref)[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(rows.y))                                              # деревья читают перемешанные входы: связь со временем разрушена
    junk = H.mod(rows, np.ones(len(rows.y), bool), ell=lambda e: e[perm], X=lambda x: x[perm])
    assert np.array_equal(base, same)
    assert not np.array_equal(base, W.walk(rows, var, tree=junk, refit=ref)[0])
    lin_only = W.walk(rows, W.Variant("lin", "lin"), refit=ref)[0]
    assert np.array_equal(lin_only, np.zeros(len(lin_only)))                         # LIN-часть при этом отказывает, всё делают деревья


def test_gbm_nr_trees_do_not_read_dropped_column():
    rows, _ = gbm_panel()
    ref = H.last_month_starts(rows, 1)
    nr = W.Variant("nr", "gbm", tree_cols=(0,))
    noisy = H.mod(rows, np.ones(len(rows.y), bool), X=lambda x: np.column_stack([x[:, 0], np.random.default_rng(3).normal(size=len(x)) * 100]))
    a, b = W.walk(rows, nr, refit=ref)[0], W.walk(noisy, nr, refit=ref)[0]
    assert np.array_equal(a, b) and np.abs(a).max() > 0.05
    full = W.walk(noisy, W.Variant("full", "gbm"), refit=ref)[0]
    assert not np.array_equal(full, a)


def test_inactive_boundary_is_exactly_min_pool_dates():
    rows, _ = H.panel(n=520, w=0.5, th=(0.3,), seed=6)
    first = next(s for s in W.walk(rows, W.Variant("lin", "lin"))[1] if s.active)
    days = H.month_days(rows, first.D)
    on = W.fit_month(rows, first.D, days, W.Variant("lin", "lin"), W.RSpec(min_pool=first.n_dates))[1]
    off = W.fit_month(rows, first.D, days, W.Variant("lin", "lin"), W.RSpec(min_pool=first.n_dates + 1))
    assert on.active and not off[1].active and np.array_equal(off[0], np.zeros(len(days)))


def test_snapshot_fields_and_values():
    rows, _ = H.panel(nt=3, n=620, h=1, w=0.6, th=(0.35,), seed=11)
    D = H.last_month_starts(rows)[0]
    _, s = W.fit_month(rows, D, H.month_days(rows, D), W.Variant("lin", "lin"))
    P = np.flatnonzero(rows.tp < D)
    assert s.v == "proc_r/1" and s.D == np.datetime64(D, "ns") and s.n_pairs == len(P) and s.n_dates == len(np.unique(rows.d[P])) and s.active
    assert len(s.gain_blocks) == 3 and 2 <= s.won <= 3 and s.point in W.RSpec().lams and s.level_dev <= 1e-12
    for u in range(3):                                                               # c_T, m_T, κ — по бумаге, независимый расчёт
        x0 = (rows.y * np.exp(-rows.base_ln))[P][rows.tk[P] == u]
        c = np.quantile(x0, 0.99)
        assert np.isclose(s.c_T[u], c) and np.isclose(s.m_T[u], np.minimum(x0, c).mean()) and np.isclose(s.kappa[u], s.c_T[u] / s.m_T[u])
    r = s.row()
    assert r["point"] == json.dumps(s.point) and {"g1", "g2", "g3", "won", "n_dates", "n_pairs", "level_dev", "params"} <= set(r)
    assert set(json.loads(r["params"])) == {"w", "lam", "trees", "theta", "ok"}


def test_two_runs_are_bitwise_equal_lin_and_gbm():
    rows, _ = gbm_panel()
    ref = H.last_month_starts(rows, 2)
    for var in (W.Variant("lin", "lin"), W.Variant("gbm", "gbm")):
        (a, sa), (b, sb) = W.walk(rows, var, refit=ref), W.walk(rows, var, refit=ref)
        assert np.array_equal(a, b) and [s.row() for s in sa] == [s.row() for s in sb]
