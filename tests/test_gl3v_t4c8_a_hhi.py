"""Р6-K8A, K8-1: HHi — сжатие отклонений веса по бумаге; θ = 0 ⇔ δ ≡ 0 (выход родителя побитно), штраф на δ, PIT, S на применённом множителе."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import walk as W
from models_v2.gl3v.t4c7.lin import Rows
from models_v2.gl3v.t4c8 import anc2 as A, anc2_i as H


def synth(n=620, w_true=(0.2, 0.6, 1.0), noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-01-02", periods=n + 1)
    fr = []
    for k, w in enumerate(w_true):
        core, ell = -8 + rng.normal(0, 0.3, n), rng.normal(0, 0.4, n)
        fr.append(pd.DataFrame(dict(date=days[:n], tp=days[1:], tk=k, core=core, ell=ell, y=np.exp(core + w * ell + noise * rng.normal(size=n)))))
    d = pd.concat(fr).sort_values(["date", "tk"]).reset_index(drop=True)
    return d, A.anchor_rows(d["tk"], d["date"], d["tp"], d["y"], d["core"], d["ell"])


def test_grid_is_10_1_01_and_theta_zero_is_outside_lambda_list():
    assert H.LAMS == (10.0, 1.0, 0.1)


def test_delta_recovers_weights_with_tiny_penalty_and_shrinks_with_large():
    d, rows = synth(n=300, noise=0.0)
    des = A.AnchorDesign(delta=True)
    lo, hi = des.fit(rows, 1e-9), des.fit(rows, 1e6)
    assert np.allclose(lo.w + lo.delta, [0.2, 0.6, 1.0], atol=2e-3)       # w + δ_i — вес бумаги
    assert np.abs(hi.delta).max() < 1e-3 and 0.0 <= hi.w <= 1.0           # λ → ∞ ⇒ δ ≡ 0 (S1)
    s = [np.sum(des.fit(rows, lam).delta ** 2) for lam in (0.01, 0.1, 1.0, 10.0)]
    assert all(a > b for a, b in zip(s, s[1:]))                           # штраф действует: Σδ² убывает с λ
    assert np.allclose(hi.w + hi.delta, A.AnchorDesign().fit(rows).w, atol=5e-3)   # при δ ≡ 0 — вес S1 (допуск ftol L-BFGS-B)


def test_w_fixed_half_keeps_weight_and_penalizes_deviations():
    d, rows = synth(n=300, noise=0.0)
    p = A.AnchorDesign(delta=True, w_fixed=0.5).fit(rows, 1e-9)
    assert p.w == 0.5 and np.allclose(p.w + p.delta, [0.2, 0.6, 1.0], atol=2e-3)


def test_theta_zero_equals_parent_bitwise_s1_and_half():
    d, rows = synth()
    parent, _ = A.anchor_walk(rows)
    lnf, snaps = H.walk(rows, ref="s1", lams=())                          # в сетке только θ = 0 ⇒ δ ≡ 0 ⇒ строка = S1
    assert np.array_equal(lnf, parent) and all(s.point is None for s in snaps)
    pool = A.pool(rows.base_ln, rows.base_ln + rows.ell)
    lnf2, snaps2 = H.walk(rows, ref="half", pool_ln=pool, lams=())
    assert np.array_equal(lnf2, pool) and all(s.point is None for s in snaps2)


def test_hhi_chosen_on_heterogeneous_weights_and_beats_s1():
    d, rows = synth(w_true=(0.0, 0.5, 1.0), noise=0.03)
    s1, _ = A.anchor_walk(rows)
    lnf, snaps = H.walk(rows, ref="s1")
    chosen = [s for s in snaps if s.point is not None]
    assert chosen and all(s.point in H.LAMS and s.params["lam"] == s.point and len(s.params["delta"]) == 3 for s in chosen)
    assert all(s.level_dev <= 1e-12 and s.won >= 2 for s in chosen)
    m = rows.d >= chosen[0].D
    r = rows.take(np.flatnonzero(m))
    assert W.m17(r.y, lnf[m], r.tk) < W.m17(r.y, s1[m], r.tk)
    last = chosen[-1].params
    assert np.argsort(np.array(last["delta"]) + last["w"]).tolist() == [0, 1, 2]


def test_half_parent_keeps_w_half_and_inactive_months_are_parent():
    d, rows = synth(w_true=(0.0, 0.5, 1.0), noise=0.03)
    pool = A.pool(rows.base_ln, rows.base_ln + rows.ell)
    lnf, snaps = H.walk(rows, ref="half", pool_ln=pool)
    assert not snaps[0].active and (lnf[rows.d < next(s.D for s in snaps if s.active)] == pool[rows.d < next(s.D for s in snaps if s.active)]).all()
    assert all(s.params["w"] == 0.5 for s in snaps if s.point is not None) and any(s.point is not None for s in snaps)
    with pytest.raises(ValueError):
        H.walk(rows, ref="half")                                          # пул без pool_ln — отказ
    with pytest.raises(ValueError):
        H.walk(rows, ref="x")


def test_pit_future_rows_do_not_change_past_issues():
    d, rows = synth(w_true=(0.0, 0.5, 1.0), noise=0.03)
    lnf, _ = H.walk(rows)
    past = rows.d <= np.datetime64(pd.Timestamp("2018-12-31"))
    y2, e2 = rows.y.copy(), rows.ell.copy()
    y2[~past], e2[~past] = y2[~past] * 4.0, -e2[~past]
    lnf2, _ = H.walk(Rows(rows.tk, e2, rows.X, rows.base_ln, y2, rows.d, rows.tp))
    assert np.array_equal(lnf[past], lnf2[past])
    assert np.array_equal(lnf[past], H.walk(rows.take(np.flatnonzero(past)))[0])


def test_pool_uses_closed_pairs_strictly_before_D():
    d, rows = synth(n=400)
    D = np.datetime64(pd.Timestamp("2018-06-01"))
    days = np.flatnonzero((rows.d >= D) & (rows.d < D + np.timedelta64(20, "D")))
    _, snap = H.fit_month(rows, D, days)
    P = W.closed(rows.tp, D)
    assert snap.n_pairs == len(P) and (rows.tp[P] < D).all() and snap.n_dates == len(np.unique(rows.d[P]))
