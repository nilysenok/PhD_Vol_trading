"""xgbtik st8 (круг 2, Т14): мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает).

Мутант пойман, если ячейка расходится с независимым пересчётом (`T.oracle`), падает сама или (для чистых функций) нарушает известные значения.
Мутанты: окно опоры W + 1 лет; регрессия опоры захватывает валидационный / прогнозный год; деревья получили окно опоры; α и 1 − α перепутаны; α проигнорирована;
fb — среднее ln RV по всем строкам; j из дня t+1; j без защиты (деление на ноль / отрицательный rv_d / inf); набор p4 с чужим входом;
общий выбор по кривым другой ступени (в коде и в таблице источников). Для каждого проверен и немутированный пакет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st8_cell as K
import test_gl3v_xgbtik_st8_helpers as T

from models_v2.gl3v.xgbtik import st8_cell as C, st8_har as R

CELL, HAR, STG = "st8_cell.py", "st8_har.py", "st8_stages.py"
RET = "return tr, va, fin, te, win(tr, year - 1), win(fin, year)"
N = 40  # деревьев в итоговой модели: заметная разница прогнозов
KW = K.KW
CAUGHT = (AssertionError, ValueError, np.linalg.LinAlgError, KeyError, FloatingPointError)


def final_differs(cm, v: str, df=None) -> bool:
    """Прогноз итоговой ячейки расходится с независимым пересчётом (или ячейка упала)."""
    df = T.spanel() if df is None else df
    try:
        out, meta, _ = T.final(cm, "T6_" + v[1:], df, n=N)
    except CAUGHT:
        return True
    pred, *_ = T.oracle(df, "BBB", 5, 2018, K.COLS_OF.get(v, T.OWN7), H.GRID[0], N, **KW[v])
    return not (np.isfinite(out["yhat"]).all() and np.allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5))


def tune_coef_differs(cm, v: str) -> bool:
    df = T.spanel()
    try:
        _, meta, _ = T.tune(cm, v, df)
    except CAUGHT:
        return True
    *_, coef, _ = T.oracle(df, "BBB", 5, 2017, T.OWN7, H.GRID[0], 2, **KW[v])
    return not np.allclose(meta["har_tune"], coef, atol=1e-8)


@pytest.mark.parametrize("v", list(KW))
def test_unmutated_package_agrees_with_oracle(v):
    assert not final_differs(C, v)


FINAL_MUTANTS = {
    "window_plus_one_year": ("T14o2", CELL, "windows.jan1(ygran - W)", "windows.jan1(ygran - W - 1)"),
    "fit_with_forecast_year": ("T14o3", CELL, "year - 1), win(fin, year)", "year - 1), win(fin | te, year)"),
    "trees_get_fit_window": ("T14o2", CELL, RET, "return win(tr, year - 1), va, win(fin, year), te, win(tr, year - 1), win(fin, year)"),
    "alpha_swapped": ("T14u75", CELL, "a * p + (1.0 - a) * fb", "(1.0 - a) * p + a * fb"),
    "alpha_ignored": ("T14u50", CELL, "return p if a is None else a * p + (1.0 - a) * fb", "return p"),
    "mean_over_all_rows": ("T14u50", CELL, "float(np.mean(y[tree_mask]))", "float(np.mean(y))"),
    "jump_from_next_day": ("T14j", HAR, 'jump, rd = df["jump"].to_numpy(dtype=float), ', 'jump, rd = np.roll(df["jump"].to_numpy(dtype=float), -1), '),
    "jump_ignored": ("T14j", HAR, "return np.column_stack([x, jshare(df)]) if with_j else x", "return x"),
    "p4_wrong_input": ("T14p4", STG, 'P4 = ("rv_d", "rv_w", "rv_m", "jump")', 'P4 = ("rv_d", "rv_w", "rv_m", "rv_2w")'),
    "p122_is_own": ("T14p122", STG, 'consts.stage_cols("T3a" if kind == "OWN" else "T3b", all_cols)', 'consts.stage_cols("T3a", all_cols)'),
}


@pytest.mark.parametrize("name", list(FINAL_MUTANTS))
def test_final_mutants_caught(tmp_path, name):
    v, fname, old, new = FINAL_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, fname, old, new), "st8_cell")
    assert final_differs(cm, v), name


@pytest.mark.parametrize("old,new", [("win(tr, year - 1), win(fin, year)", "win(tr | va, year - 1), win(fin, year)"),
                                      ("windows.jan1(ygran - W)", "windows.jan1(ygran - W - 1)")])
def test_tune_fit_mutants_caught(tmp_path, old, new):  # окно модели настройки: валидационный год и W + 1
    cm = H.mod(H.mutant(tmp_path, CELL, old, new), "st8_cell")
    assert tune_coef_differs(cm, "T14o2")
    assert not tune_coef_differs(C, "T14o2")


@pytest.mark.parametrize("old,new", [("return np.where(np.isfinite(j), j, 0.0)", "return j"),
                                     ("(rd > 0) & ", ""),
                                     ("j = np.where(ok, jump / np.where(ok, rd, 1.0), 0.0)", "j = jump / rd")])
def test_jshare_guard_mutants_caught(tmp_path, old, new):  # деление на ноль, отрицательный rv_d, пропуск, inf — j = 0 и конечна
    hm = H.mod(H.mutant(tmp_path, HAR, old, new), "st8_har")
    d = pd.DataFrame({"rv_d": [2.0, 4.0, 0.0, -1.0, np.nan, 4.0, 1e-320, 5.0], "jump": [1.0, 8.0, 1.0, 1.0, 1.0, np.nan, 1e300, np.inf]})
    with np.errstate(all="ignore"):
        got = hm.jshare(d)
    assert not (np.isfinite(got).all() and np.array_equal(got, [0.5, 2.0, 0, 0, 0, 0, 0, 0]))
    np.testing.assert_array_equal(R.jshare(d), [0.5, 2.0, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("name,old,new", [("code", 'load_curves(sp["source"]', 'load_curves("T13_a"'),
                                          ("table", '"source": "T14" + _v}', '"source": "T14u50"}')])
def test_common_source_mutants_caught(tmp_path, name, old, new):
    for s, q in (("T14u75", (2.0, 1.0)), ("T14u50", (1.0, 2.0)), ("T13_a", (1.0, 2.0))):
        K.write_source(tmp_path / "cells", s, 5, 2018, q)
    pkg = H.mutant(tmp_path / "m", CELL if name == "code" else STG, old, new)
    cm = H.mod(pkg, "st8_cell")
    _, meta, _ = cm.run_stage_cell(T.spanel(), "T6_14u75", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path / "cells", True)
    assert meta["point"] != 1  # верно — точка 1 по кривым T14u75; мутант взял чужие кривые
    _, ok, _ = C.run_stage_cell(T.spanel(), "T6_14u75", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path / "cells", True)
    assert ok["point"] == 1
