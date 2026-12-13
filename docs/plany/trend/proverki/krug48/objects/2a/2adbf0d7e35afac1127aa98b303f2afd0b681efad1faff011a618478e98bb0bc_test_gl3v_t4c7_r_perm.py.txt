"""Р5-C7R: подача входов контролей и абляций (`t4c7/perm.py`): LINk, GBMp, к2, абляции, GBM.nr; формула p к2. Мутанты: сдвиг через `np.roll`, ℓ в сдвиге LINk, ℓ в перестановке к2,
перестановка столбцов порознь, блок 22 вместо 66 на h22, деревья GBMp видят несдвинутое."""
from __future__ import annotations

import numpy as np
import pytest

import t4c7_e_synth as H
import t4c7_r_synth as SY
from models_v2.gl3v.t4c7 import ladder as LD, perm as PM, walk as W


def rows_of(h, n=700):
    return SY.ctx(h, n=n)["rows"]


@pytest.mark.parametrize("h", [1, 5, 22])
def test_linK_shifts_blocks_without_wrap_and_keeps_ell(h):
    r = rows_of(h)
    R, tree, var = PM.prepare(r, h, "LINk", LD.recipe(h, "LINk"))
    assert tree is None and np.array_equal(R.ell, r.ell) and np.array_equal(R.base_ln, r.base_ln) and var.kind == "lin"
    for t in np.unique(r.tk):
        i = np.flatnonzero(r.tk == t)
        assert np.isnan(R.X[i[:252]]).all() and np.array_equal(R.X[i[252:]], r.X[i[:-252]])   # ровно 252 назад, первые 252 — NaN, без переноса с конца


def test_gbmp_trees_see_shifted_ell_and_x_while_lin_part_is_unshifted():
    r = rows_of(1)
    R, tree, var = PM.prepare(r, 1, "GBMp", LD.recipe(1, "GBMp"))
    assert var.kind == "gbm" and np.array_equal(R.X, r.X) and np.array_equal(R.ell, r.ell)
    i = np.flatnonzero(r.tk == 0)
    assert np.isnan(tree.ell[i[:252]]).all() and np.array_equal(tree.ell[i[252:]], r.ell[i[:-252]]) and np.array_equal(tree.X[i[252:]], r.X[i[:-252]])


@pytest.mark.parametrize("h,blk", [(1, 22), (5, 22), (22, 66)])
def test_c2k_permutes_all_blocks_together_in_blocks_of_h_length_ell_untouched(h, blk):
    r = rows_of(h, 900)
    rec = PM.perm_recipe(h, LD.recipe(h, "LIN"))
    assert rec["block_len"] == blk and rec["seeds"] == tuple(range(1, 20))
    R, tree, var = PM.prepare(r, h, "C2k", rec, 3)
    assert tree is None and np.array_equal(R.ell, r.ell) and var.kind == "lin" and not np.array_equal(R.X, r.X)
    for t in np.unique(r.tk):
        i = np.flatnonzero(r.tk == t)
        assert np.array_equal(np.sort(R.X[i], axis=0), np.sort(r.X[i], axis=0))                     # значения те же, порядок иной
        src = [np.flatnonzero((r.X[i] == row).all(1))[0] for row in R.X[i][:2 * blk]]
        assert src[:blk] == list(range(src[0], src[0] + blk))                                       # внутри блока порядок сохранён (все столбцы одним индексом)
    R2 = PM.prepare(r, h, "C2k", rec, 4)[0]
    assert not np.array_equal(R.X, R2.X)                                                            # seed меняет перестановку


def test_abl_recipes_drop_one_block_or_ell_from_lin_and_trees():
    rec = LD.recipe(1, "GBM")
    r = rows_of(1)
    R, _, v = PM.prepare(r, 1, "x", PM.abl_recipe(rec, "CMP"))
    assert R.X.shape[1] == 4 and v.use_ell and v.tree_ell
    R, _, v = PM.prepare(r, 1, "x", PM.abl_recipe(rec, "ℓ"))
    assert R.X.shape[1] == 6 and not v.use_ell and not v.tree_ell and v.kind == "gbm"


def test_gbm_nr_trees_do_not_see_r_and_D1H_has_one_block_and_no_ell():
    r = rows_of(1)
    _, _, v = PM.prepare(r, 1, "GBM.nr", LD.recipe(1, "GBM.nr"))
    assert v.tree_cols == (0, 1, 2, 3, 4)
    R, _, v = PM.prepare(r, 1, "D1H", LD.recipe(1, "D1H"))
    assert R.X.shape[1] == 1 and not v.use_ell
    R, _, v = PM.prepare(rows_of(5), 5, "LIN.cp", LD.recipe(5, "LIN.cp"))
    assert R.X.shape[1] == 3 and v.use_ell


def test_c2k_p_formula_known_answer_and_ties_count_against_F():
    f = {"m17": 0.20, "d1": 0.30}
    sc = lambda sd: {"m17": 0.21 if sd > 3 else 0.20, "d1": 0.31}                                  # три перестановки не хуже F (ничья считается), D1 — ни одной  # noqa: E731
    out = PM.c2k(sc, f)
    assert out["n_le"] == 3 and out["p"] == pytest.approx(4 / 20) and out["n_le_d1"] == 0 and out["p_d1"] == pytest.approx(1 / 20) and len(out["m17_perm"]) == 19


def test_ladder_recipes_cover_every_run_id():
    for h in LD.HS:
        for i in LD.IDS[h]:
            if i not in ("B0", "F", "G"):
                assert LD.recipe(h, i) is not None, (h, i)
    assert W.RSpec().n_blocks == 3
