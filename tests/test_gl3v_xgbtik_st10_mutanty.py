"""xgbtik st10 (круг 3, Т15): мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает).

Мутант пойман, если ячейка расходится с независимым пересчётом (`T.oracle`: компоненты явными циклами, МНК numpy, xgboost напрямую) или падает сама.
Мутанты: w0 / m0 захватывают день t+1; окно w0 из 6 дней; w0 без дня t; окно m0 из 23 дней; компоненты по строкам всех бумаг вперемешку;
компоненты после обрезки окна (история начата заново); j0 из дня t+1; j0 / регрессия без защиты от rv ≤ 0 и пропуска; j0 выброшена из опоры; опора оценена
с валидационным / прогнозным годом; деревья на 23 входах вместо 25; общий выбор по кривым чужого источника и только по году Y. Для каждого проверен и немутированный пакет.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st10_helpers as T
import test_gl3v_xgbtik_st10_cell as K

from models_v2.gl3v.xgbtik import st10_cell as C

CELL, HAR, STG = "st10_cell.py", "st10_har.py", "st10_stages.py"
N = 40  # деревьев в итоговой модели: заметная разница прогнозов
CAUGHT = (AssertionError, ValueError, np.linalg.LinAlgError, KeyError, FloatingPointError)
W0 = 'g.transform(lambda s: s.rolling(W_DAYS, min_periods=1).mean())'
M0 = 'g.transform(lambda s: s.rolling(M_DAYS, min_periods=1).mean())'
JMP = 'p["jump"].to_numpy(dtype=float)'


def final_differs(cm, stage: str, df=None) -> bool:
    """Прогноз и коэффициенты итоговой ячейки расходятся с независимым пересчётом (или ячейка упала)."""
    jump = stage.endswith("j")
    df = T.spanel() if df is None else df
    try:
        with np.errstate(all="ignore"):
            out, meta, _ = T.final(cm, stage, df, n=N)
            pred, _, coef, _, _ = T.oracle(df, "BBB", 5, 2018, T.TREE, H.GRID[0], N, jump=jump)
        ok = np.isfinite(out["yhat"]).all() and np.allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
        return not (ok and np.allclose(meta["har_final"], coef, atol=1e-8))
    except CAUGHT:
        return True


def tune_coef_differs(cm, stage: str) -> bool:
    df, jump = T.spanel(), stage.endswith("j_5")
    try:
        _, meta, _ = T.tune(cm, stage, df)
        coef = T.oracle(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 2, jump=jump)[2]
    except CAUGHT:
        return True
    return not np.allclose(meta["har_tune"], coef, atol=1e-8)


@pytest.mark.parametrize("stage", ["T12_15", "T12_15j"])
def test_unmutated_package_agrees_with_oracle(stage):
    assert not final_differs(C, stage)
    assert not final_differs(C, stage, T.spanel(post=T.dirty))
    assert not tune_coef_differs(C, stage.replace("T12_15", "T15") + "_5" if stage == "T12_15" else "T15j_5")


FINAL_MUTANTS = {
    "w0_takes_next_day": ("T12_15", HAR, W0, W0.replace("s.rolling", "s.shift(-1).rolling")),
    "m0_takes_next_day": ("T12_15", HAR, M0, M0.replace("s.rolling", "s.shift(-1).rolling")),
    "w0_window_6_days": ("T12_15", HAR, "W_DAYS, M_DAYS = 5, 22", "W_DAYS, M_DAYS = 6, 22"),
    "w0_without_day_t": ("T12_15", HAR, W0, W0.replace("s.rolling", "s.shift(1).rolling")),
    "m0_window_23_days": ("T12_15", HAR, "W_DAYS, M_DAYS = 5, 22", "W_DAYS, M_DAYS = 5, 23"),
    "tickers_mixed": ("T12_15", HAR, 'g = p.groupby("ticker", sort=False)["rv"]',
                      'p = p.sort_values("date", kind="stable")\n    g = p.groupby(lambda i: 0)["rv"]'),
    "components_after_window_cut": ("T12_15", CELL, "c = components(panel)",
                                    "c = pd.concat([components(q) for q in (panel[panel[\"date\"] < pd.Timestamp(year - 2, 1, 1)], "
                                    "panel[panel[\"date\"] >= pd.Timestamp(year - 2, 1, 1)])])"),
    "j0_from_next_day": ("T12_15j", HAR, JMP, 'p.groupby("ticker", sort=False)["jump"].shift(-1).to_numpy(dtype=float)'),
    "j0_ignored": ("T12_15j", HAR, 'if with_j else []', 'if False else []'),
    "fit_with_forecast_year": ("T12_15", CELL, 'bfin=_base(df, y, fin, sp["jump"])', 'bfin=_base(df, y, fin | te, sp["jump"])'),
    "trees_23_inputs": ("T12_15", STG, "return own + list(EXTRA)", "return own"),
}


@pytest.mark.parametrize("name", list(FINAL_MUTANTS))
def test_final_mutants_caught(tmp_path, name):
    stage, fname, old, new = FINAL_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, fname, old, new), "st10_cell")
    assert final_differs(cm, stage), name


def test_usable_guard_mutant_caught(tmp_path):  # строка с d0, w0 или m0 ≤ 0 вне регрессии
    cm = H.mod(H.mutant(tmp_path, HAR, "(x > 0).all(axis=1)", "np.ones(len(x), dtype=bool)"), "st10_cell")
    assert final_differs(cm, "T12_15j", T.spanel(post=T.dirty))


@pytest.mark.parametrize("old,new", [("ok = np.isfinite(rv) & (rv > 0) & np.isfinite(jmp)", "ok = np.isfinite(rv) & np.isfinite(jmp)"),
                                     ('"j0": np.where(np.isfinite(j0), j0, 0.0)', '"j0": j0')])
def test_j0_guard_mutants_caught(tmp_path, old, new):  # j0 = 0 при rv ≤ 0, пропуске, нечисловом jump и переполнении (ячейка эти строки не использует — проверка на функции)
    hm = H.mod(H.mutant(tmp_path, HAR, old, new), "st10_har")
    with np.errstate(all="ignore"):
        got = hm.components(K.j0_frame())["j0"].to_numpy()
    assert not (np.isfinite(got).all() and np.array_equal(got, K.J0_EXPECTED))


def test_fit_with_validation_year_caught(tmp_path):  # модель настройки: опора оценена с валидационным годом
    cm = H.mod(H.mutant(tmp_path, CELL, 'btr=_base(df, y, tr, sp["jump"])', 'btr=_base(df, y, tr | va, sp["jump"])'), "st10_cell")
    assert tune_coef_differs(cm, "T15_5")
    assert not tune_coef_differs(C, "T15_5")


@pytest.mark.parametrize("name,fname,old,new", [
    ("source_of_other_stage", STG, '"source": "T15_5"}', '"source": "T15j_5"}'),
    ("only_year_Y", CELL, 'per_year = load_per_year(sp["source"], h, year, grid, root)',
     'per_year = {year: load_per_year(sp["source"], h, year, grid, root)[year]}')])
def test_multi_source_mutants_caught(tmp_path, name, fname, old, new):
    for y, q, qj in ((2017, (1.0, 5.0), (5.0, 1.0)), (2018, (3.0, 2.0), (2.0, 3.0))):
        K.write_source(tmp_path / "cells", "T15_5", 5, y, q)
        K.write_source(tmp_path / "cells", "T15j_5", 5, y, qj)
    cm = H.mod(H.mutant(tmp_path / "m", fname, old, new), "st10_cell")
    _, meta, _ = cm.run_stage_cell(T.spanel(), "T12_15", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path / "cells", True)
    assert meta["point"] != 0, name  # верно — точка 0 (среднее по якорям 2017–2018 источника T15_5)
    _, ok, _ = C.run_stage_cell(T.spanel(), "T12_15", "BBB", 5, 2018, T.COLS, H.GRID, 1, tmp_path / "cells", True)
    assert ok["point"] == 0
