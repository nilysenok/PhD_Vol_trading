"""Тестировщик C7, лист T: PIT прохода `t4c7/walk.py`. Мутанты карточек: h1 № 1, 2, 16; h5 № 1, 2, 3; h22 № 1, 2, 3 (закрытость пары, «закрыто + 1», эмбарго / V_b в T_b,
обучение внутри бустинга на пуле шире T_b). Каждый тест: на честном коде проходит, на подложенной ошибке падает (`MU.caught`)."""
from __future__ import annotations

import functools

import numpy as np
import pytest

import t4c7_e_synth as H
import test_gl3v_t4c7_t_mut as MU
from models_v2.gl3v.t4c7 import gbm as GB
from models_v2.gl3v.t4c7 import walk as W

VAR = W.Variant("lin", "lin")


@functools.lru_cache(maxsize=None)
def panel(h):
    return H.panel(n=520, h=h, w=0.5, th=(0.3, -0.2), seed=5)[0]


def same(a, b):
    (la, sa), (lb, sb) = a, b
    return (np.array_equal(la, lb) and sa.point == sb.point and np.array_equal(sa.gain_blocks, sb.gain_blocks, equal_nan=True)
            and sa.c_T == sb.c_T and sa.params == sb.params)


def corrupted_target_is_not_read(h, mask_of):
    rows = panel(h)
    D = H.last_month_starts(rows)[0]
    days, spec = H.month_days(rows, D), W.RSpec(embargo=h)
    bad = H.mod(rows, mask_of(rows, D), y=lambda y: y * 9.0)
    assert same(W.fit_month(rows, D, days, VAR, spec), W.fit_month(bad, D, days, VAR, spec))


@pytest.mark.parametrize("h", [1, 5, 22])
def test_t01_pool_closed_by_tplus_not_by_date_h1_n1_h5_n1_h22_n1(h):
    """Мутант: закрытость по d < D вместо t⁺ < D — цель пары с t⁺ ≥ D (h > 1: d < D ≤ t⁺) попадает в пул (№ 142, 167)."""
    ck = lambda: corrupted_target_is_not_read(h, lambda r, D: r.tp >= D)  # noqa: E731
    MU.caught(ck, (W, "fit_month", ("closed(rows.tp, D)", "closed(rows.d, D)")))


@pytest.mark.parametrize("h", [1, 5, 22])
def test_t02_pool_pair_with_tplus_eq_D_not_read_h1_n1_h5_n2_h22_n2(h):
    """Мутант: пул t⁺ ≤ D («закрыто + 1», № 102): порча y пары с t⁺ = D меняет прогноз."""
    ck = lambda: corrupted_target_is_not_read(h, lambda r, D: r.tp == D)  # noqa: E731
    assert (panel(h).tp == H.last_month_starts(panel(h))[0]).any()           # пара с t⁺ = D в кадре есть: проверка не пустая
    MU.caught(ck, (W, "closed", (' - np.timedelta64(1, "ns")', "")))


def block_check(h):
    rows = panel(h)
    D = H.last_month_starts(rows)[0]
    P = W.closed(rows.tp, D)
    bl = W.blocks_of(rows.d, rows.tp, P, W.RSpec(embargo=h))
    assert len(bl) == 3
    for T, V in bl:
        assert len(T) > 0 and not set(T) & set(V)                           # V_b ∉ T_b (№ 99)
        assert rows.tp[T].max() < rows.d[V].min()                           # эмбарго h сессий: пара T_b не перекрывает горизонт V_b


@pytest.mark.parametrize("h", [1, 5, 22])
def test_t03_validation_block_not_in_training_and_embargo_h1_n2_h5_n3_h22_n3(h):
    """Мутанты: V_b входит в T_b; эмбарго снято; эмбарго меньше h (22 → 11)."""
    ck = lambda: block_check(h)  # noqa: E731
    MU.caught(ck, (W, "blocks_of", ("P[tp[P] < cal[i]]", "P")))
    MU.caught(ck, (W, "blocks_of", (" - spec.embargo", "")))
    if h > 1:
        MU.caught(ck, (W, "blocks_of", (" - spec.embargo", " - spec.embargo // 2")))


def default_spec_check(h):
    rows = panel(h)
    D = H.last_month_starts(rows)[0]
    seen = []
    orig = W.blocks_of
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(W, "blocks_of", lambda *a, **k: seen.append(orig(*a, **k)) or seen[-1])
        W.fit_month(rows, D, H.month_days(rows, D), VAR)
    assert seen and all(rows.tp[T].max() < rows.d[V].min() for T, V in seen[0])


@pytest.mark.parametrize("h", [5, 22])
def test_t05_default_spec_must_not_overlap_blocks_for_long_horizon_h5_n3_h22_n3(h):
    """Проход с `RSpec()` по умолчанию (как в run.py) на кадре h: T_b без пар, закрывающихся внутри горизонта V_b (Д1, № 228).
    Мутант: эмбарго «из данных» снова равно 1 при любом h."""
    default_spec_check(h)
    MU.caught(lambda: default_spec_check(h), (W, "blocks_of", ("int((np.searchsorted(cal, tp[P]) - np.searchsorted(cal, d[P])).max())", "1")))


@functools.lru_cache(maxsize=None)
def gbm_rows():
    return H.panel(nt=4, n=1100, h=1, w=0.0, th=(0.0,), amp=0.35, shape=60.0, extra_x=2, seed=1)[0]


def gbm_fit_sizes():
    rows = gbm_rows()
    D = H.last_month_starts(rows)[0]
    P = W.closed(rows.tp, D)
    allowed = {len(T) for T, _ in W.blocks_of(rows.d, rows.tp, P, W.RSpec())} | {len(P)}
    sizes, orig = [], GB.GbmDesign.fit
    with pytest.MonkeyPatch.context() as mp:
        def rec(self, r, point, lin, rows_tree=None):
            sizes.append(len(r.y))
            return orig(self, r, point, lin, rows_tree)
        mp.setattr(GB.GbmDesign, "fit", rec)
        W.fit_month(rows, D, H.month_days(rows, D), W.Variant("gbm", "gbm"))
    assert sizes and len(rows.y) > len(P)
    assert set(sizes) <= allowed, "деревья и b_i обучены на строках шире T_b / пула месяца"


def test_t04_gbm_selection_trains_on_T_b_only_h1_n16():
    """Мутант: деревья в выборе числа деревьев и b_i обучены на всех строках кадра, а не на T_b (V_b и будущее в обучении, № 99)."""
    MU.caught(gbm_fit_sizes, (W, "_select_trees", ("gbm.fit(rT, n, lp, tT)", "gbm.fit(rows, n, lp, tree)")))
