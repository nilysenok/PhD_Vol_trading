"""Р5-C7E: PIT прохода (`t4c7/walk.py`) — пул t⁺ < D строго, порча y после D, выбор не видит блок валидации (эмбарго h)."""
from __future__ import annotations

import numpy as np
import pytest

import t4c7_e_synth as H
from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.t4c7 import lin as LN
from models_v2.gl3v.t4c7 import walk as W

VARS = [W.Variant("anc", "anc"), W.Variant("lin", "lin"), W.Variant("lin_noell", "lin", use_ell=False)]


def same(a, b):
    (la, sa), (lb, sb) = a, b
    return np.array_equal(la, lb) and sa.point == sb.point and sa.gain_blocks[0] == sb.gain_blocks[0] and sa.c_T == sb.c_T


def test_pool_is_strictly_closed_pairs():
    rows, _ = H.panel(n=400, h=5)
    D = np.datetime64("2018-12-03")
    P = W.closed(rows.tp, D)
    assert (rows.tp == D).any() and (rows.tp[P] < D).all() and len(P) == int((rows.tp < D).sum())


def test_pool_pair_with_tplus_eq_D_is_not_read_and_mutant_plus_one_is_caught(monkeypatch):
    rows, _ = H.panel(n=520, h=1, w=0.5, th=(0.3, -0.2), seed=3)
    D = H.last_month_starts(rows)[0]
    days, bad = H.month_days(rows, D), None
    bad = H.mod(rows, rows.tp == D, y=lambda y: y * 50.0)
    var = W.Variant("lin", "lin")
    assert same(W.fit_month(rows, D, days, var), W.fit_month(bad, D, days, var))
    mut = lambda tp, D_: PR.closed_pool(np.asarray(tp, "datetime64[ns]"), np.datetime64(D_, "ns"))  # noqa: E731  (t⁺ ≤ D)
    monkeypatch.setattr(W, "closed", mut)
    assert not same(W.fit_month(rows, D, days, var), W.fit_month(bad, D, days, var))


@pytest.mark.parametrize("var", VARS, ids=lambda v: v.name)
@pytest.mark.parametrize("h", [1, 5])
def test_corrupting_y_with_tplus_ge_D_changes_nothing(var, h):
    rows, _ = H.panel(n=520, h=h, w=0.5, th=(0.3, -0.2), seed=5)
    D = H.last_month_starts(rows)[0]
    days = H.month_days(rows, D)
    bad = H.mod(rows, rows.tp >= D, y=lambda y: y * 9.0)
    spec = W.RSpec(embargo=h)
    assert same(W.fit_month(rows, D, days, var, spec), W.fit_month(bad, D, days, var, spec))


def test_corrupting_y_with_tplus_ge_D_changes_nothing_gbm():
    rows, _ = H.panel(nt=4, n=1100, h=1, amp=0.35, th=(0.0,), shape=60.0, extra_x=2, seed=1)
    D = H.last_month_starts(rows)[0]
    days = H.month_days(rows, D)
    bad = H.mod(rows, rows.tp >= D, y=lambda y: y * 9.0)
    var = W.Variant("gbm", "gbm")
    a, b = W.fit_month(rows, D, days, var), W.fit_month(bad, D, days, var)
    assert a[1].point is not None and a[1].point[1] > 0 and same(a, b)


expected_blocks = H.expected_blocks


def spy_fit(monkeypatch):
    calls, orig = [], LN.LinDesign.fit

    def spy(self, r, lam, maxiter=500):
        calls.append(r)
        return orig(self, r, lam, maxiter)

    monkeypatch.setattr(LN.LinDesign, "fit", spy)
    return calls


@pytest.mark.parametrize("h", [1, 5, 22])
def test_selection_fits_see_only_rows_before_validation_block(monkeypatch, h):
    rows, _ = H.panel(n=620, h=h, w=0.5, th=(0.3,), seed=4)
    D = H.last_month_starts(rows)[0]
    P, exp = expected_blocks(rows, D)
    calls = spy_fit(monkeypatch)
    W.fit_month(rows, D, H.month_days(rows, D), W.Variant("lin", "lin"), W.RSpec(embargo=h))
    assert len(calls) == 10                                              # 3 блока × 3 λ + итоговая подгонка на P
    for b, (T, Vb) in enumerate(exp):
        assert not set(T) & set(Vb) and rows.tp[T].max() < rows.d[Vb].min()
        for r in calls[3 * b: 3 * b + 3]:
            assert sorted(zip(r.tk.tolist(), r.d.tolist())) == sorted(zip(rows.tk[T].tolist(), rows.d[T].tolist()))
    assert len(calls[9].y) == len(P)


def test_embargo_zero_mutant_is_caught(monkeypatch):
    rows, _ = H.panel(n=620, h=5, w=0.5, th=(0.3,), seed=4)
    D = H.last_month_starts(rows)[0]
    _, exp = expected_blocks(rows, D)
    calls = spy_fit(monkeypatch)
    W.fit_month(rows, D, H.month_days(rows, D), W.Variant("lin", "lin"), W.RSpec(embargo=0))
    assert any(calls[b * 3].tp.max() >= rows.d[exp[b][1]].min() for b in range(3))   # T_b заходит в окно признаков V_b: мутант виден


def test_corrupting_last_validation_block_does_not_touch_selection_fits(monkeypatch):
    rows, _ = H.panel(n=620, h=5, w=0.5, th=(0.3,), seed=4)
    D = H.last_month_starts(rows)[0]
    _, exp = expected_blocks(rows, D)
    bad = H.mod(rows, exp[2][1], y=lambda y: y * 9.0)
    ys = []
    for r in (rows, bad):
        calls = spy_fit(monkeypatch)
        W.fit_month(r, D, H.month_days(rows, D), W.Variant("lin", "lin"), W.RSpec(embargo=5))
        ys.append([c.y.copy() for c in calls])
    assert all(np.array_equal(a, b) for a, b in zip(ys[0][:9], ys[1][:9])) and not np.array_equal(ys[0][9], ys[1][9])
