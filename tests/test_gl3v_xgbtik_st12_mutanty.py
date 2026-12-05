"""xgbtik st12 (круг 5, Т17): мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает).

Мутант пойман, если компоненты расходятся с явными циклами (`T.comps12`) или ячейка расходится с независимым пересчётом (`T.oracle`) или падает сама.
Мутанты: d1 / d2 из дней t+1 и t (заглядывание и сдвиг), лишний лаг, по чужой бумаге; v0 из дня t+1; среднее объёма без дня t; окно объёма 23 дня; пол по всем строкам вместо
обучающих; пол сверху вместо снизу; пол не применён к строкам прогноза; пол не применён к цели оценки опоры; пол изменил цель деревьев; пол изменил цель метрики; опора оценена
с валидационным / прогнозным годом; общий выбор — медиана вместо среднего, только по году Y, по чужому источнику; итоговая модель не с выбранным n_estimators
(общий выбор и своя настройка). Для каждого проверен и немутированный пакет.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st11_cell as K
import test_gl3v_xgbtik_st12_cell as KC
import test_gl3v_xgbtik_st12_helpers as T

from models_v2.gl3v.xgbtik import st12_cell as C, st12_har as R

CELL, HAR, STG = "st12_cell.py", "st12_har.py", "st12_stages.py"
N = 40  # деревьев в итоговой модели: заметная разница прогнозов
CAUGHT = (AssertionError, ValueError, np.linalg.LinAlgError, KeyError, FloatingPointError)
LAGS = '"d1": g["rv"].shift(1), "d2": g["rv"].shift(2)'
VOLMEAN = 'g["volume"].transform(lambda s: s.rolling(VOL_DAYS, min_periods=1).mean())'


def low_target_panel():
    """Панель p: у 6 обучающих (2016) и 6 валидационных (2017) строк BBB цель y5 почти нуль (ниже любого пола) — пол цели оценки, цель деревьев и метрика различимы."""
    def post(d):
        for y in (2016, 2017):
            d.loc[d.index[(d["ticker"] == "BBB") & (d["date"].dt.year == y)][50:56], "y5"] = 1e-8
        return d
    return T.spanel("p", post=post)


def start_filled_panel(var="l"):
    """Цель первых трёх строк каждой бумаги задана (в синтетике у l она пропущена из-за d1 / d2): строки с d1 / d2 = пропуск попадают в выборку, как в реальном снимке."""
    def post(d):
        for t in T.TICKERS:
            d.loc[d.index[d["ticker"] == t][:3], "y5"] = 1.3
        return d
    return T.spanel(var, post=post)


def comps_differ(hm, df=None) -> bool:
    """Компоненты расходятся с независимыми циклами (или функция упала)."""
    df = T.spanel(post=T.dirty) if df is None else df
    try:
        with np.errstate(all="ignore"):
            got = hm.components(df)
            for t in T.TICKERS:
                sub = df[df["ticker"] == t].sort_values("date")
                for k, v in T.comps12(sub["rv"], sub["rsv_neg"], sub["volume"]).items():
                    if not np.allclose(got.loc[sub.index, k].to_numpy(), v, atol=1e-12, equal_nan=True):
                        return True
        return False
    except CAUGHT:
        return True


def final_differs(cm, var: str, df=None, n=N) -> bool:
    """Прогноз, коэффициенты, пол и метрика итоговой ячейки расходятся с независимым пересчётом (или ячейка упала)."""
    df = T.spanel(var) if df is None else df
    try:
        with np.errstate(all="ignore"):
            out, meta, _ = cm.final_cell(df, T.STAGE[var][2], "BBB", 5, 2018, T.COLS, H.GRID, 0, n, 1, True)
            pred, _, coef, floor, _, _ = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], n, var)
            pv, dv, _, _, _, _ = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], n, var)
        va = ((dv["date"] >= T.jan(2017)) & (dv["date"] < T.jan(2018)) & (dv["tp5"] < T.jan(2018))).to_numpy()
        r, yh = dv.loc[va, "y5"].to_numpy(), pv.loc[dv.loc[va, "date"]].to_numpy()
        with np.errstate(all="ignore"):
            q = float(np.mean(r / np.exp(yh) - np.log(r / np.exp(yh)) - 1.0))
        ok = np.isfinite(out["yhat"]).all() and np.allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
        fl = (meta["floor_final"] is None and floor is None) or (meta["floor_final"] is not None and floor is not None and abs(meta["floor_final"] - floor) < 1e-9)
        return not (ok and fl and np.allclose(meta["har_final"], coef, atol=1e-8) and abs(meta["qlike_val_best"] - q) < 1e-4 * max(1.0, abs(q)))
    except CAUGHT:
        return True


def tune_coef_differs(cm, var: str, df=None) -> bool:
    df = T.spanel(var) if df is None else df
    try:
        _, meta, _ = cm.tune_cell(df, T.STAGE[var][1], "BBB", 5, 2018, T.COLS, H.GRID, 1, H.TEST_NS)
        coef = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 2, var)[2]
    except CAUGHT:
        return True
    return not np.allclose(meta["har_tune"], coef, atol=1e-8)


PANELS = {"default": lambda v: T.spanel(v), "tiny": lambda v: KC.tiny_forecast_panel(), "lowy": lambda v: low_target_panel()}


@pytest.mark.parametrize("var", T.VARS)
def test_unmutated_package_agrees_with_oracle(var):
    assert not comps_differ(R)
    for name in ("default", "tiny", "lowy") if var == "p" else ("default",):
        assert not final_differs(C, var, PANELS[name](var)), name
    assert not final_differs(C, var, T.spanel(var, post=T.dirty))
    assert not tune_coef_differs(C, var)


COMP_MUTANTS = {
    "d1_d2_from_next_days": (LAGS, '"d1": g["rv"].shift(-1), "d2": g["rv"].shift(0)'),
    "d1_d2_extra_lag": (LAGS, '"d1": g["rv"].shift(2), "d2": g["rv"].shift(3)'),
    "d1_d2_other_tickers": (LAGS, '"d1": p["rv"].shift(1), "d2": p["rv"].shift(2)'),
    "v0_from_next_day": ('vol = p["volume"].to_numpy(dtype=float)', 'vol = g["volume"].shift(-1).to_numpy(dtype=float)'),
    "volume_mean_without_day_t": (VOLMEAN, VOLMEAN.replace("s.rolling", "s.shift(1).rolling")),
    "volume_window_23_days": ("VOL_DAYS = 22", "VOL_DAYS = 23"),
}


@pytest.mark.parametrize("name", list(COMP_MUTANTS))
def test_component_mutants_caught(tmp_path, name):
    old, new = COMP_MUTANTS[name]
    hm = H.mod(H.mutant(tmp_path, HAR, old, new), "st12_har")
    assert comps_differ(hm), name


@pytest.mark.parametrize("name,var", [("d1_d2_from_next_days", "l"), ("d1_d2_other_tickers", "l"), ("v0_from_next_day", "o"), ("volume_mean_without_day_t", "o"),
                                      ("volume_window_23_days", "o")])
def test_component_mutants_change_the_cell_too(tmp_path, name, var):  # и в ячейке (опора l / o), а не только в функции компонент
    old, new = COMP_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, HAR, old, new), "st12_cell")
    df = start_filled_panel(var)
    assert not final_differs(C, var, df) and (final_differs(cm, var, df) or tune_coef_differs(cm, var, df)), name


FLOOR_MUTANTS = {
    "floor_by_all_rows": ("p", "default", HAR, "    floor = floor_of(d, var)\n", "    floor = floor_of(df, var)\n"),
    "floor_from_above": ("p", "default", HAR, "np.maximum(x, floor)", "np.minimum(x, floor)"),
    "floor_not_applied_to_forecast_rows": ("p", "tiny", HAR, "    ok = usable(df, var, floor)\n    out[ok] = design(df, var, floor)[ok] @ coef",
                                           "    ok = usable(df, var)\n    out[ok] = design(df, var, None)[ok] @ coef"),
    "floor_not_applied_to_estimation_target": ("p", "lowy", HAR, "yt = np.maximum(yt, np.log(floor + EPS) if floor + EPS > 0 else -np.inf)", "yt = yt"),
    "floor_changes_tree_target": ("p", "lowy", CELL, "yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin[0], grid[pt], n, n_jobs)",
                                  "yhat, s2_tr = _final(c.df, c.cols, c.rv, np.maximum(c.y, np.log(c.bfin[1][1] + 1e-10)), c.fin, c.te, c.bfin[0], grid[pt], n, n_jobs)"),
    "floor_changes_metric_target": ("p", "lowy", CELL, 'common=True, source=c.sp["source"],\n                   qlike_val_best=cell._qlike(c.rv[c.va], yv))',
                                    'common=True, source=c.sp["source"],\n                   qlike_val_best=cell._qlike(np.maximum(c.rv[c.va], c.btr[1][1]), yv))'),
}


@pytest.mark.parametrize("name", list(FLOOR_MUTANTS))
def test_floor_mutants_caught(tmp_path, name):
    var, panel, fname, old, new = FLOOR_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, fname, old, new), "st12_cell")
    assert final_differs(cm, var, PANELS[panel](var)), name


FINAL_MUTANTS = {
    "fit_with_forecast_year": ("l", CELL, 'bfin=_base(df, y, fin, sp["var"])', 'bfin=_base(df, y, fin | te, sp["var"])'),
    "fit_with_forecast_year_p": ("p", CELL, 'bfin=_base(df, y, fin, sp["var"])', 'bfin=_base(df, y, fin | te, sp["var"])'),
    "fit_with_forecast_year_o": ("o", CELL, 'bfin=_base(df, y, fin, sp["var"])', 'bfin=_base(df, y, fin | te, sp["var"])'),
}


@pytest.mark.parametrize("name", list(FINAL_MUTANTS))
def test_final_fit_mutants_caught(tmp_path, name):
    var, fname, old, new = FINAL_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, fname, old, new), "st12_cell")
    assert final_differs(cm, var), name


@pytest.mark.parametrize("var", T.VARS)
def test_fit_with_validation_year_caught(tmp_path, var):  # модель настройки: опора (и пол) оценены с валидационным годом
    cm = H.mod(H.mutant(tmp_path, CELL, 'btr=_base(df, y, tr, sp["var"])', 'btr=_base(df, y, tr | va, sp["var"])'), "st12_cell")
    assert tune_coef_differs(cm, var) and not tune_coef_differs(C, var)


@pytest.mark.parametrize("old,new", [("c.bfin[0], grid[pt], n, n_jobs)", "c.bfin[0], grid[pt], 2000, n_jobs)")])
def test_final_model_with_wrong_n_caught(tmp_path, old, new):  # итоговая модель общего выбора обучена не на выбранном n (4), а на 2000 деревьях
    cm = H.mod(H.mutant(tmp_path, CELL, old, new), "st12_cell")
    assert final_differs(cm, "o", n=4) and not final_differs(C, "o", n=4)


def test_tune_final_model_with_wrong_n_caught(tmp_path):  # своя настройка: итог обучен не на выбранном bn
    cm = H.mod(H.mutant(tmp_path, CELL, "c.bfin[0], grid[bi], bn, n_jobs)", "c.bfin[0], grid[bi], 2000, n_jobs)"), "st12_cell")
    df = T.spanel("l")
    bad = cm.tune_cell(df, "T17l_5", "BBB", 5, 2018, T.COLS, H.GRID, 1, H.TEST_NS)
    ok = C.tune_cell(df, "T17l_5", "BBB", 5, 2018, T.COLS, H.GRID, 1, H.TEST_NS)
    pred = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[ok[1]["point"]], ok[1]["n_estimators"], "l")[0]
    np.testing.assert_allclose(ok[0]["yhat"], T.pick(pred, ok[0]["date"]), atol=1e-5)
    assert not np.allclose(bad[0]["yhat"], T.pick(pred, bad[0]["date"]), atol=1e-5)


def multi_point(pkg_cell, cells, stage="T12_17l", var="l") -> int:
    return pkg_cell.run_stage_cell(T.spanel(var), stage, "BBB", 5, 2018, T.COLS, H.GRID, 1, cells, True)[1]["point"]


def test_pick_median_instead_of_mean_mutant_caught(tmp_path):
    cells = tmp_path / "cells"
    for y in (2017, 2018):
        K.write_source(cells, "T17l_5", 5, y, K.skew_q(1.0, 2.5, 5))  # среднее точки 0 ≈ 3,35 > 2,5 (точка 1); медиана точки 0 = 1 < 2,5
    old = "means.append([float(np.mean([m[k] for m in maps.values()])) for k in ks])"
    cm = H.mod(H.mutant(tmp_path / "m", "st6_pick.py", old, old.replace("np.mean", "np.median")), "st12_cell")
    assert multi_point(cm, cells) == 0 and multi_point(C, cells) == 1


def write_two_sources(cells):
    """T17l_5: среднее по годам 2017–2018 — точка 0 (2,0 против 3,5); по одному 2018 году и у источника T17p_5 выбрана была бы точка 1."""
    for y, q, qs in ((2017, K.const_q(1.0, 5.0), K.const_q(5.0, 1.0)), (2018, K.const_q(3.0, 2.0), K.const_q(2.0, 3.0))):
        K.write_source(cells, "T17l_5", 5, y, q)
        K.write_source(cells, "T17p_5", 5, y, qs)


def test_multi_only_year_Y_mutant_caught(tmp_path):
    write_two_sources(tmp_path / "cells")
    old = 'per_year = load_per_year(sp["source"], h, year, grid, root)'
    cm = H.mod(H.mutant(tmp_path / "m", CELL, old, 'per_year = {year: load_per_year(sp["source"], h, year, grid, root)[year]}'), "st12_cell")
    assert multi_point(cm, tmp_path / "cells") == 1 and multi_point(C, tmp_path / "cells") == 0


def test_multi_source_of_other_stage_mutant_caught(tmp_path):
    write_two_sources(tmp_path / "cells")
    cm = H.mod(H.mutant(tmp_path / "m", STG, '"source": f"T17{_v}_5"}', '"source": "T17p_5"}'), "st12_cell")
    assert multi_point(cm, tmp_path / "cells") == 1 and multi_point(C, tmp_path / "cells") == 0
