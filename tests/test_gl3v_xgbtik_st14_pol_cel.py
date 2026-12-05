"""xgbtik st14 / st12: пол ограничивает снизу ТОЛЬКО цель оценки опоры (T18gp, T18gp12, T17p); цель деревьев и метрик — исходная.

Замечание проверяющего (`proverki/VERIFY_TIK_T18.md`, п. 8, мутант M6): цель оценки опоры без пола (`st14_har.fit`) не ловилась тестами st14 — только st12.
Известный ответ: (1) на малой таблице с известными числами коэффициенты опоры = МНК по явной формуле с целью max(ln(RV + EPS), ln(пол + EPS)), пол — 1-й процентиль d0 строк маски;
у варианта без пола (g) цель не меняется; (2) в ячейке на панели, где у обучающих и валидационных строк BBB цель почти нуль (ниже пола), прогноз, коэффициенты и метрика совпадают
с независимым пересчётом (деревья и метрики — по исходной цели). Мутанты (копии пакета; фрагмент не найден — тест падает): цель оценки без пола в st14_har и в st12_har;
цель деревьев с полом; цель метрики с полом; для gp12 (отбор признаков) — тот же M6.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st12_mutanty as M12
import test_gl3v_xgbtik_st14_cell as KC
import test_gl3v_xgbtik_st14_helpers as T
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import consts, st12_cell as C12, st12_har as R12, st14_cell as C, st14_har as R

EPS = consts.EPS
TARGET_OLD = "yt = np.maximum(yt, np.log(floor + EPS) if floor + EPS > 0 else -np.inf)"
TARGET_NEW = "yt = yt"
TREE_OLD = "yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin[0], grid[pt], n, n_jobs)"
TREE_NEW = "yhat, s2_tr = _final(c.df, c.cols, c.rv, np.maximum(c.y, np.log(c.bfin[1][1] + 1e-10)), c.fin, c.te, c.bfin[0], grid[pt], n, n_jobs)"
METRIC_OLD = 'common=True, source=c.sp["source"],\n                   qlike_val_best=cell._qlike(c.rv[c.va], yv))'
METRIC_NEW = 'common=True, source=c.sp["source"],\n                   qlike_val_best=cell._qlike(np.maximum(c.rv[c.va], c.btr[1][1]), yv))'
CAUGHT = KC.CAUGHT


def table(n=120, low=3):
    """Таблица (d0, w0, m0, sn0, v0), цель y = ln(RV + EPS) с `low` значениями почти нуль (ниже ln пола) и маска: последние 20 строк вне обучения."""
    rng = np.random.default_rng(3)
    x = np.exp(rng.normal(size=(n, 3)))
    d = pd.DataFrame({"d0": x[:, 0], "w0": x[:, 1], "m0": x[:, 2], "sn0": 0.5 + 0.1 * rng.normal(size=n), "v0": 0.2 * rng.normal(size=n)})
    y = (0.2 + 0.5 * np.log(d["d0"]) + 0.3 * np.log(d["w0"]) + 0.1 * np.log(d["m0"]) + 0.4 * d["v0"] + 0.02 * rng.normal(size=n)).to_numpy().copy()
    y[:low] = -30.0
    mask = np.arange(n) < n - 20
    return d, y, mask


def reference(d, y, mask, floored: bool, v0: bool):
    """(коэффициенты, пол) явной формулой: [1, ln d0, ln w0, ln m0, sn0 (+ v0)] по строкам маски; у пола — d0, w0, m0 ≥ пол и цель ≥ ln(пол + EPS)."""
    dm, ym = d[mask], y[mask]
    f = float(np.percentile(np.sort(dm["d0"].to_numpy()), 1.0))
    x = dm[["d0", "w0", "m0"]].to_numpy()
    x = np.maximum(x, f) if floored else x
    X = np.column_stack([np.ones(len(dm)), np.log(x), dm["sn0"]] + ([dm["v0"]] if v0 else []))
    return np.linalg.lstsq(X, np.maximum(ym, np.log(f + EPS)) if floored else ym, rcond=None)[0], f


def fit_wrong(hm, var: str, v0: bool) -> bool:
    """Коэффициенты или пол `hm.fit` расходятся с явной формулой (или функция упала)."""
    d, y, mask = table()
    try:
        coef, floor = hm.fit(d, y, mask, var)
        ref, f = reference(d, y, mask, var in ("gp", "p"), v0)
        return not (np.allclose(coef, ref, atol=1e-9) and (floor is None if var in ("g", "o") else floor == pytest.approx(f)))
    except CAUGHT:
        return True


def test_table_is_not_empty_target_below_floor_changes_coefficients():
    d, y, mask = table()
    a, f = reference(d, y, mask, True, True)
    raw = np.linalg.lstsq(np.column_stack([np.ones(mask.sum()), np.log(np.maximum(d[mask][["d0", "w0", "m0"]].to_numpy(), f)), d[mask]["sn0"], d[mask]["v0"]]), y[mask], rcond=None)[0]
    assert (y[mask] < np.log(f + EPS)).sum() == 3 and not np.allclose(a, raw, atol=1e-2)  # условие теста: без пола в цели ответ иной


@pytest.mark.parametrize("hm, var, v0", [(R, "gp", True), (R, "g", True), (R12, "p", False), (R12, "o", True)])
def test_fit_known_answer_target_floored_from_below_only_with_floor(hm, var, v0):
    assert not fit_wrong(hm, var, v0)


@pytest.mark.parametrize("fname, mod, var, v0", [("st14_har.py", "st14_har", "gp", True), ("st12_har.py", "st12_har", "p", False)])
def test_mutant_target_without_floor_is_caught_in_fit(tmp_path, fname, mod, var, v0):  # M6
    hm = H.mod(H.mutant(tmp_path, fname, TARGET_OLD, TARGET_NEW), mod)
    assert fit_wrong(hm, var, v0), f"{mod}: цель оценки без пола не поймана"


def low_y_panel():
    """spike_panel (st14): у 6 обучающих (2016) и 6 валидационных (2017) строк BBB цель y5 почти нуль — ниже любого пола."""
    def post(d):
        for y in (2016, 2017):
            d.loc[d.index[(d["ticker"] == "BBB") & (d["date"].dt.year == y)][50:56], "y5"] = 1e-8
        return d
    return T.spike_panel(post=post)


def test_low_y_panel_has_target_rows_below_floor_in_training():
    df = low_y_panel()
    _, d, _, floor, _, _, _ = T.oracle14(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 2, "gp")
    assert int(((d["y5"] < floor) & (d["tp5"] < T12.jan(2018))).sum()) >= 6


def test_unmutated_gp_cells_agree_with_oracle_on_low_target_panel():
    df = low_y_panel()
    assert not KC.final_differs(C, "gp", df) and not KC.final_differs(C, "g", df)
    assert KC.final_differs(C, "gp", df, clip=False)  # пересчёт без границ — иной ответ: панель не пуста


CELL_MUTANTS = {
    "estimation_target_without_floor": ("st14_har.py", TARGET_OLD, TARGET_NEW),
    "floor_changes_tree_target": ("st14_cell.py", TREE_OLD, TREE_NEW),
    "floor_changes_metric_target": ("st14_cell.py", METRIC_OLD, METRIC_NEW),
}


@pytest.mark.parametrize("name", list(CELL_MUTANTS))
def test_gp_cell_mutants_are_caught(tmp_path, name):  # T18gp
    fname, old, new = CELL_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, fname, old, new), "st14_cell")
    assert KC.final_differs(cm, "gp", low_y_panel()), name


@pytest.mark.parametrize("name", list(CELL_MUTANTS))
def test_gp12_cell_mutants_are_caught(registered, tmp_path, name):  # T18gp12: отобранные признаки, та же опора с полом
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017])
    df, sel = low_y_panel(), ["rv_w", "jump", "rv", "w0", "m0"]
    assert not KC.final_differs(C, "gp", df, cols=sel, root=cells, stage_var="gp12")
    fname, old, new = CELL_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path / "m", fname, old, new), "st14_cell")
    assert KC.final_differs(cm, "gp", df, cols=sel, root=cells, stage_var="gp12"), name


def test_t17p_unmutated_agrees_and_estimation_target_mutant_is_caught(tmp_path):  # T17p (st12): пол в цели оценки
    df = M12.low_target_panel()
    assert not M12.final_differs(C12, "p", df)
    cm = H.mod(H.mutant(tmp_path, "st12_har.py", TARGET_OLD, TARGET_NEW), "st12_cell")
    assert M12.final_differs(cm, "p", df)
