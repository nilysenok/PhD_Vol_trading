"""xgbtik st18 (круг 7, лист Л4): мутации — подложенная ошибка в КОПИИ пакета обязана быть поймана тестами листа (на исправленном коде те же проверки проходят).

Мутанты: фильтр опоры снят; степень 1/λ заменена на λ; лаг скачка J_{t−5} заменён лагом 1; окно 6,5 года вместо 5,5; окно снято; окно без маски обучения (будущее в МНК);
граница окна перевёрнута; пол Т20ок по строкам вне окна; границы v0 Т20ок по строкам вне окна.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T14
import test_gl3v_xgbtik_st18_cell as K
import test_gl3v_xgbtik_st18_har as HR
from test_gl3v_xgbtik_st14_helpers import eight  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import st18_cell as C0, st18_har as R0

HAR = "st18_har.py"
CELL = "st18_cell.py"
# (имя, файл, было, стало, чем ловится)
MUTANTS = [
    ("filtr_snyat", HAR, 'z = np.where(replaced(df, f), f["mean"], raw_forecast(df, f))', 'z = np.where(np.isfinite(raw_forecast(df, f)), raw_forecast(df, f), f["mean"])', "har"),
    ("stepen_lambda", HAR, "** (1.0 / LAM), EPS)", "** LAM, EPS)", "har"),
    ("lag5_zamenen_lagom1", HAR, 'JCOLS = ("jump", "jump_lag1", "jump_lag5")', 'JCOLS = ("jump", "jump_lag1", "jump_lag1")', "har"),
    ("okno_6_5_let", HAR, "WINDOW_MONTHS = 66", "WINDOW_MONTHS = 78", "har"),
    ("okno_perevernuto", HAR, 'np.asarray(dates, dtype="datetime64[ns]") >= np.datetime64', 'np.asarray(dates, dtype="datetime64[ns]") <= np.datetime64', "har"),
    ("okno_snyato", CELL, 'win = fit_mask & window_mask(df["date"], first_day)', "win = fit_mask", "cell"),
    ("budushchee_v_mnk", CELL, 'win = fit_mask & window_mask(df["date"], first_day)', 'win = window_mask(df["date"], first_day)', "future"),
    ("pol_ok_vne_okna", CELL, 'fit_gp(df, y, win, "gp")', 'fit_gp(df, y, fit_mask, "gp")', "cell"),
    ("granicy_v0_vne_okna", CELL, "bounds_of(df[win])", "bounds_of(df[fit_mask])", "cell"),
]


def har_broken(R) -> bool:
    """Проверки чистых функций (как в test_gl3v_xgbtik_st18_har) на модуле R: True — хоть одна не выполнена."""
    try:
        with np.errstate(all="ignore"):
            df, rv = HR.synth()
            f = R.fit(df, rv, np.ones(len(df), bool))
            inner = (rv > rv.min()) & (rv < rv.max())
            bad = not np.allclose(f["coef"], HR.TRUE, atol=1e-9) or not np.allclose(R.predict(df, f, 0.0)[inner], np.log(rv)[inner], atol=1e-9)
            far = df.iloc[[0]].copy()
            far[list(R.REGS)] = 50.0
            bad = bad or not R.replaced(far, f)[0] or not np.isclose(R.predict(far, f, 0.0)[0], np.log((rv ** 0.625).mean() ** (1 / 0.625)))
            d = pd.to_datetime(["2012-06-30", "2012-07-01", "2017-12-29"])
            return bad or R.window_mask(d, pd.Timestamp("2018-01-01")).tolist() != [False, True, True]
    except (AssertionError, ValueError, KeyError, np.linalg.LinAlgError):
        return True


def setup_cell(pkg, tmp_path):
    cells = tmp_path / "cells"
    cells.mkdir()
    T14.write_gains(cells, 5, [2017])
    H.mod(pkg, "st14_stages").K_SEL = 3
    return cells


def future_changes(cm, df, root) -> bool:
    """Замена целей строк года прогноза (дата t ≥ 01.01.2018) меняет прогноз года у справки T20l_0 / T20ok_0 — признак заглядывания вперёд."""
    df2 = df.copy()
    after = df2["date"] >= T12.jan(2018)
    for h in (1, 5, 22):
        df2.loc[after, f"y{h}"] = df2.loc[after, f"y{h}"] * 7.0 + 1.0
    for var in ("l", "ok"):
        a = cm.zero_cell(df, f"T20{var}_0", "BBB", 5, 2018, T12.COLS, 1, root)[0]["yhat"].to_numpy()
        b = cm.zero_cell(df2, f"T20{var}_0", "BBB", 5, 2018, T12.COLS, 1, root)[0]["yhat"].to_numpy()
        if not np.array_equal(a, b):
            return True
    return False


def test_true_code_passes_all_checks(tmp_path, eight):  # noqa: F811
    cells = tmp_path / "cells"
    cells.mkdir()
    T14.write_gains(cells, 5, [2017])
    from models_v2.gl3v.xgbtik import st14_stages
    k, st14_stages.K_SEL = st14_stages.K_SEL, 3
    try:
        df = K.panel18()
        assert not har_broken(R0)
        assert not K.zero_differs(C0, "l", df, cells) and not K.zero_differs(C0, "ok", df, cells) and not future_changes(C0, df, cells)
    finally:
        st14_stages.K_SEL = k


@pytest.mark.parametrize("name,fname,old,new,how", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_is_caught(name, fname, old, new, how, tmp_path, eight):  # noqa: F811
    pkg = H.mutant(tmp_path, fname, old, new)
    if how == "har":
        caught = har_broken(H.mod(pkg, "st18_har"))
        if not caught and fname == HAR:  # мутация окна видна и на ячейке: окно реально отсекает строки
            cells = setup_cell(pkg, tmp_path)
            cm = H.mod(pkg, "st18_cell")
            df = K.panel18()
            caught = K.zero_differs(cm, "l", df, cells) or K.zero_differs(cm, "ok", df, cells)
    else:
        cells = setup_cell(pkg, tmp_path)
        cm, df = H.mod(pkg, "st18_cell"), K.panel18()
        caught = future_changes(cm, df, cells) if how == "future" else (K.zero_differs(cm, "l", df, cells) or K.zero_differs(cm, "ok", df, cells))
    assert caught, f"мутант {name} не пойман"
