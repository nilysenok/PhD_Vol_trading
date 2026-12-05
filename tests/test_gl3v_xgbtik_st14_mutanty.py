"""xgbtik st14 (круг 6, Т18): мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает; для каждого проверен и немутированный пакет).

Мутант пойман, если ячейка расходится с независимым пересчётом (`T.oracle14`, `final_differs`), число задетых строк неверно или ступень даёт не те входы деревьев.
Мутанты: границы по всем строкам вместо обучающих; границы (суженные) применены и к обучению; применена только верхняя / только нижняя граница; границы модели настройки
использованы для итоговой (и итоговой — для настройки); строки прогноза / валидации не ограничены; опора оценена с прогнозным годом; отбор признаков по моделям якоря Y вместо Y−1;
деревья получили все собственные признаки вместо отобранных; пол не применён вместе с границами (gp); общий выбор по чужому источнику.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st11_cell as K
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_cell as KC
import test_gl3v_xgbtik_st14_helpers as T
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import st14_cell as C, st14_har as R, st14_stages as S

CELL, HAR, STG = "st14_cell.py", "st14_har.py", "st14_stages.py"
BOUNDS = "    bd_tr, bd_fin = bounds_of(df[tr]), bounds_of(df[fin])\n"
CLIP = 'df["v0"].clip(lower=lo, upper=hi)'
SEL = ["rv_w", "jump", "rv", "w0", "m0"]  # отбор миниатюры: три лучших по T.GAIN якоря Y−1 (в порядке cols) + w0, m0


def tune_differs(cm, var, df=None) -> bool:
    """Модель настройки (коэффициенты, границы, число задетых строк валидации, прогноз) расходится с пересчётом по tune_train — или ячейка упала."""
    df = T.spike_panel() if df is None else df
    try:
        with np.errstate(all="ignore"):
            out, meta, _ = cm.tune_cell(df, T.STAGE[var][1], "BBB", 5, 2018, T12.COLS, H.GRID, 1, H.TEST_NS)
            pred, _, coef, _, _, _, bd = T.oracle14(df, "BBB", 5, 2018, T.TREE, H.GRID[meta["point"]], meta["n_estimators"], var)
            _, dv, coef_t, _, _, _, bd_t = T.oracle14(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 2, var)
        n_val = KC.outside(dv, bd_t[0], bd_t[1], "2017-01-01", "2017-12-25")
        return not (np.allclose(meta["har_tune"], coef_t, atol=1e-8) and np.allclose(meta["v0_bounds_tune"], bd_t) and np.allclose(meta["v0_bounds_final"], bd)
                    and meta["n_clip_val"] == n_val and np.allclose(out["yhat"], T12.pick(pred, out["date"]), atol=1e-5))
    except KC.CAUGHT:
        return True


def test_unmutated_package_agrees_with_oracle():
    for var in ("g", "gp"):
        assert not KC.final_differs(C, var) and not tune_differs(C, var)


FINAL_MUTANTS = {
    "bounds_by_all_rows": ("g", CELL, BOUNDS, "    bd_tr, bd_fin = bounds_of(df), bounds_of(df)\n"),
    "bounds_by_all_rows_gp": ("gp", CELL, BOUNDS, "    bd_tr, bd_fin = bounds_of(df), bounds_of(df)\n"),
    "training_clipped_too": ("g", HAR, "    d = df[mask]\n", "    d = clipped(df[mask], (df[mask]['v0'].quantile(0.05), df[mask]['v0'].quantile(0.95)))\n"),
    "only_upper_bound": ("g", HAR, CLIP, 'df["v0"].clip(upper=hi)'),
    "only_lower_bound": ("g", HAR, CLIP, 'df["v0"].clip(lower=lo)'),
    "tune_bounds_for_final_model": ("g", CELL, BOUNDS, "    bd_tr, bd_fin = bounds_of(df[tr]), bounds_of(df[tr])\n"),
    "forecast_rows_not_clipped": ("g", CELL, BOUNDS, "    bd_tr, bd_fin = bounds_of(df[tr]), (-np.inf, np.inf)\n"),
    "fit_with_forecast_year": ("g", CELL, "bfin=_base(df, y, fin, sp[\"var\"], bd_fin)", "bfin=_base(df, y, fin | te, sp[\"var\"], bd_fin)"),
    "floor_not_applied_with_bounds": ("gp", HAR, '    floor = floor_of(d, "p") if var == "gp" else None\n', "    floor = None\n"),
}


@pytest.mark.parametrize("name", list(FINAL_MUTANTS))
def test_final_mutants_caught(tmp_path, name):
    var, fname, old, new = FINAL_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, fname, old, new), "st14_cell")
    assert KC.final_differs(cm, var), name


TUNE_MUTANTS = {
    "bounds_by_all_rows": ("g", CELL, BOUNDS, "    bd_tr, bd_fin = bounds_of(df), bounds_of(df)\n"),
    "final_bounds_for_tune_model": ("g", CELL, BOUNDS, "    bd_tr, bd_fin = bounds_of(df[fin]), bounds_of(df[fin])\n"),
    "validation_rows_not_clipped": ("g", CELL, BOUNDS, "    bd_tr, bd_fin = (-np.inf, np.inf), bounds_of(df[fin])\n"),
    "only_upper_bound": ("gp", HAR, CLIP, 'df["v0"].clip(upper=hi)'),
}


@pytest.mark.parametrize("name", list(TUNE_MUTANTS))
def test_tune_mutants_caught(tmp_path, name):
    var, fname, old, new = TUNE_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, fname, old, new), "st14_cell")
    assert tune_differs(cm, var) and not tune_differs(C, var), name


def test_fit_with_validation_year_caught(tmp_path):  # модель настройки: опора оценена с валидационным годом
    cm = H.mod(H.mutant(tmp_path, CELL, 'btr=_base(df, y, tr, sp["var"], bd_tr)', 'btr=_base(df, y, tr | va, sp["var"], bd_tr)'), "st14_cell")
    assert tune_differs(cm, "g")


def selected_cols(pkg, tmp_path) -> list:
    """Входы деревьев якоря 2018, как их отдаёт `cols_for` пакета (gains: якорь Y−1 = 2017 — T.GAIN, якорь Y = 2018 — другой набор)."""
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017])
    T.write_gains(cells, 5, [2018], {**{k: 0.0 for k in T.GAIN}, "rv_d": 100.0, "rv_m": 90.0, "rv_2w": 80.0})
    st = H.mod(pkg, "st14_stages")
    st.K_SEL = 3
    return st.cols_for("T18g12_5", 5, 2018, T12.COLS, cells)


def test_unmutated_selection_is_by_previous_year_top_k_plus_w0_m0(tmp_path):
    from models_v2.gl3v.xgbtik import st14_stages
    old = st14_stages.K_SEL
    st14_stages.K_SEL = 3
    try:
        cells = tmp_path / "cells"
        T.write_gains(cells, 5, [2017])
        T.write_gains(cells, 5, [2018], {**{k: 0.0 for k in T.GAIN}, "rv_d": 100.0, "rv_m": 90.0, "rv_2w": 80.0})
        assert st14_stages.cols_for("T18g12_5", 5, 2018, T12.COLS, cells) == SEL
    finally:
        st14_stages.K_SEL = old


SEL_MUTANTS = {
    "gains_of_anchor_year_instead_of_previous": ("gain_path(t, h, year - 1, root)", "gain_path(t, h, year, root)"),
    "all_own_columns_instead_of_selected": ("        own = select_features(gains, own, K_SEL)\n", "        own = own\n"),
}


@pytest.mark.parametrize("name", list(SEL_MUTANTS))
def test_selection_mutants_caught(tmp_path, name):
    old, new = SEL_MUTANTS[name]
    pkg = H.mutant(tmp_path / "m", STG, old, new)
    assert selected_cols(pkg, tmp_path / "c") != SEL, name


def test_all_own_columns_mutant_gives_other_tree_forecast(registered, tmp_path):  # и в ячейке: деревья с 23 (здесь 7) входами вместо отобранных
    pkg = H.mutant(tmp_path / "m", STG, SEL_MUTANTS["all_own_columns_instead_of_selected"][0], SEL_MUTANTS["all_own_columns_instead_of_selected"][1])
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017])
    df, args = T.spike_panel(), (T.STAGE["g12"][2], "BBB", 5, 2018, T12.COLS, H.GRID, 0, 4, 1, True, cells)
    H.mod(pkg, "st14_stages").K_SEL = 3
    good, bad = C.final_cell(df, *args), H.mod(pkg, "st14_cell").final_cell(df, *args)
    assert good[1]["cols"] == SEL and bad[1]["n_features"] == 9 and not np.allclose(good[0]["yhat"], bad[0]["yhat"])


def test_multi_source_of_other_stage_mutant_caught(registered, tmp_path):
    cells = tmp_path / "cells"
    T.write_gains(cells, 5, [2017])
    for y, q, qs in ((2017, K.const_q(1.0, 5.0), K.const_q(5.0, 1.0)), (2018, K.const_q(3.0, 2.0), K.const_q(2.0, 3.0))):
        K.write_source(cells, "T18g12_5", 5, y, q)
        K.write_source(cells, "T18gp12_5", 5, y, qs)
    pkg = H.mutant(tmp_path / "m", STG, '"source": f"T18{_n}_5"}', '"source": "T18gp12_5"}')
    H.mod(pkg, "st14_stages").K_SEL = 3
    cm = H.mod(pkg, "st14_cell")
    run = lambda mod: mod.run_stage_cell(T.spike_panel(), "T12_18g12", "BBB", 5, 2018, T12.COLS, H.GRID, 1, cells, True)[1]["point"]  # noqa: E731
    assert run(C) == 0 and run(cm) == 1
