"""Р5-C7R: дефект Д1 тестировщика (эмбарго по умолчанию не зависело от h, класс № 99) и граница LightGBM без информативных входов (GBMp на первых 252 сессиях бумаги)."""
from __future__ import annotations

import numpy as np
import pytest
from lightgbm.basic import LightGBMError

import t4c7_e_synth as H
from models_v2.gl3v.t4c7 import gbm as GB, walk as W, walk_trees as WT


def case(h, n=620):
    rows, _ = H.panel(n=n, h=h, w=0.5, th=(0.3,), seed=4)
    return rows, W.closed(rows.tp, H.last_month_starts(rows)[0])


@pytest.mark.parametrize("h", [1, 5, 22])
def test_default_embargo_is_derived_from_data_and_equals_explicit_h(h):
    rows, P = case(h)
    auto, expl = W.blocks_of(rows.d, rows.tp, P, W.RSpec()), W.blocks_of(rows.d, rows.tp, P, W.RSpec(embargo=h))
    assert W.RSpec().embargo is None
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(auto, expl))
    assert all(rows.tp[T].max() < rows.d[V].min() for T, V in auto)               # пары T_b не доходят до окна V_b


def test_explicit_embargo_is_honored_including_zero_and_mutant_fixed_one_is_visible():
    rows, P = case(5)
    zero = W.blocks_of(rows.d, rows.tp, P, W.RSpec(embargo=0))
    assert any(rows.tp[T].max() >= rows.d[V].min() for T, V in zero)              # явное 0 не подменяется выводом из данных
    one = W.blocks_of(rows.d, rows.tp, P, W.RSpec(embargo=1))
    assert any(rows.tp[T].max() >= rows.d[V].min() for T, V in one)               # мутант «умолчание 1 при h = 5» — перекрытие (видно)


def test_embargo_from_data_is_the_largest_gap_in_sessions_not_the_first_pair():
    rows, P = case(5)
    rows.tp[P[0]] = rows.tp[P[0]] + np.timedelta64(2, "D")                         # одна пара с дырой: зазор 7 > 5
    got = W.blocks_of(rows.d, rows.tp, P, W.RSpec())
    ref = W.blocks_of(rows.d, rows.tp, P, W.RSpec(embargo=7))
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(got, ref))


def test_trees_without_informative_inputs_give_zero_trees_not_crash(monkeypatch):
    rows, P = case(1)
    lin = W.LinDesign().fit(rows.take(P), 0.1)
    tree = H.LN.Rows(rows.tk, np.full(len(rows.tk), np.nan), np.full(rows.X.shape, np.nan), rows.base_ln, rows.y, rows.d, rows.tp)
    g = WT.Trees(W.LinDesign(), W.Variant("p", "gbm"))
    gp = g.fit(rows.take(P), 50, lin, tree.take(P))
    assert gp.n_trees == 0 and np.array_equal(g.h(gp, rows.take(P)), W.LinDesign().h(lin, rows.take(P)))   # h = h_LIN побитно (П2)


def test_other_lightgbm_errors_are_not_swallowed(monkeypatch):
    def boom(*a, **k):
        raise LightGBMError("что-то другое")
    monkeypatch.setattr(GB.GbmDesign, "fit", boom)
    rows, P = case(1)
    with pytest.raises(LightGBMError):
        WT.Trees(W.LinDesign(), W.Variant("p", "gbm")).fit(rows.take(P), 50, W.LinDesign().zero(rows.X.shape[1]))


def test_gbmp_walk_with_nan_tree_inputs_equals_lin_walk():
    rows, _ = H.panel(nt=5, n=700, h=1, w=0.5, th=(0.3,), seed=2)
    nan = H.LN.Rows(rows.tk, np.full(len(rows.tk), np.nan), np.full(rows.X.shape, np.nan), rows.base_ln, rows.y, rows.d, rows.tp)
    gb = W.walk(rows, W.Variant("p", "gbm"), W.RSpec(), nan)[0]
    li = W.walk(rows, W.Variant("l", "lin"), W.RSpec())[0]
    assert np.abs(li).max() > 0 and np.array_equal(gb, li)
