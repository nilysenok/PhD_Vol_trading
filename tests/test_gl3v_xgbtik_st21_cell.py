"""xgbtik st21 (сверка IRAO новой версии): ячейки T18gp12_5d / T12_18gp12_d — исключение задетых пар только из обучения.

Известный ответ: на синтетике у строк списка цель умножена на 1000, а объём одного дня списка — 500; ячейка с исключением обязана совпасть с независимым пересчётом `oracle21`, который
этих строк не видит (опора, пол, границы v0, fallback, деревья, s²). Пустой список даёт побитно ячейки st14 (T18gp12_5 / T12_18gp12). Строки валидации и прогноза списком не меняются.
Подмена `st14_cell._setup` существует только внутри вызова: после него (и после ошибки) функция прежняя.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st11_cell as K
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st13_helpers as X
import test_gl3v_xgbtik_st14_helpers as T14
import test_gl3v_xgbtik_st21_helpers as Y
from test_gl3v_xgbtik_st14_helpers import eight, registered  # noqa: F401  (фикстуры)

from models_v2.gl3v.xgbtik import st13_excl as E, st14_cell as C14, st21_cell as C
from models_v2.gl3v.xgbtik import st21_stages as S

EMPTY: dict = {}


@pytest.fixture
def cells(registered, tmp_path, monkeypatch):  # noqa: F811
    root = tmp_path / "cells"
    for h in (1, 5, 22):
        T14.write_gains(root, h, [2017])
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "PARY.csv", X.SPEC))
    return root


def use(monkeypatch, tmp_path, spec):
    monkeypatch.setitem(E.LISTS, "PARY", X.write_list(tmp_path / "L.csv", spec))


def tune(df, stage, cells, t="BBB", h=5, y=2018):
    mod = C if stage in S.ST21 else C14
    return mod.tune_cell(df, stage, t, h, y, T12.COLS, H.GRID, 1, H.TEST_NS, cells)


def final(df, stage, cells, t="BBB", h=5, y=2018, pt=0, n=4):
    mod = C if stage in S.ST21 else C14
    return mod.final_cell(df, stage, t, h, y, T12.COLS, H.GRID, pt, n, 1, True, cells)


def same(a, b) -> bool:
    (ra, ma, ea), (rb, mb, eb) = a, b
    skip = {"stage", "seconds", "excl", "source"}
    return ra.equals(rb) and ea.equals(eb) and {k: v for k, v in ma.items() if k not in skip} == {k: v for k, v in mb.items() if k not in skip}


def test_empty_list_equals_st14_bitwise_tune_and_final(cells, monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, EMPTY)
    df = Y.panel()
    assert same(tune(df, "T18gp12_5d", cells), tune(df, "T18gp12_5", cells)) and same(final(df, "T12_18gp12_d", cells), final(df, "T12_18gp12", cells))
    assert same(tune(df, "T18gp12_5d", cells, "AAA", 22), tune(df, "T18gp12_5", cells, "AAA", 22))


def test_final_cell_with_exclusion_matches_independent_oracle(cells):
    df = Y.panel()
    out, meta, res = final(df, "T12_18gp12_d", cells)
    ex = X.excl_dates(X.SPEC, "BBB", 5)
    o = Y.oracle21(df, "BBB", 5, 2018, Y.SEL, H.GRID[0], 4, ex)
    np.testing.assert_allclose(out["yhat"], T12.pick(o["pred"], out["date"]), atol=1e-5)
    np.testing.assert_allclose(meta["har_final"], o["coef"], atol=1e-8)
    assert meta["floor_final"] == pytest.approx(o["floor"], rel=1e-12) and meta["fallback_final"] == pytest.approx(o["fb"]) and meta["s2_tr"] == pytest.approx(o["s2"], rel=1e-5)
    assert np.allclose(meta["v0_bounds_final"], o["bounds"]) and o["n_ex"] == 13
    base = final(df, "T12_18gp12", cells)[1]
    assert meta["n_train_final"] == base["n_train_final"] - 13 and meta["cols"] == Y.SEL
    assert meta["v0_bounds_final"][1] < base["v0_bounds_final"][1] - 0.3  # спайк исключённого дня не задаёт верхнюю границу
    assert meta["floor_final"] != base["floor_final"] and not np.allclose(meta["har_final"], base["har_final"], atol=1e-3) and not np.isclose(meta["s2_tr"], base["s2_tr"], rtol=1e-3)
    pv = Y.oracle21(df, "BBB", 5, 2017, Y.SEL, H.GRID[0], 4, ex)  # модель без года Y−1 (настройка): исключены 8 строк февраля 2015
    np.testing.assert_allclose(res["yhat"], T12.pick(pv["pred"], res["date"]), atol=1e-5)
    np.testing.assert_allclose(meta["har_tune"], pv["coef"], atol=1e-8)
    assert np.allclose(meta["v0_bounds_tune"], pv["bounds"]) and pv["n_ex"] == 8 and meta["n_train_tune"] == base["n_train_tune"] - 8


def test_tune_cell_with_exclusion_matches_oracle_and_curve_min(cells):
    df = Y.panel()
    out, meta, _ = tune(df, "T18gp12_5d", cells)
    qs = [q for _, _, q in meta["qlike_val"]]
    assert len(qs) == len(H.GRID) * len(H.TEST_NS) and meta["qlike_val_best"] == min(qs)
    o = Y.oracle21(df, "BBB", 5, 2018, Y.SEL, H.GRID[meta["point"]], meta["n_estimators"], X.excl_dates(X.SPEC, "BBB", 5))
    np.testing.assert_allclose(out["yhat"], T12.pick(o["pred"], out["date"]), atol=1e-5)
    assert tune(df, "T18gp12_5", cells)[1]["qlike_val"] != meta["qlike_val"]


def test_validation_and_forecast_rows_unchanged_even_if_listed(cells):
    df = Y.panel()
    (o1, m1, e1), (o0, m0, e0) = final(df, "T12_18gp12_d", cells), final(df, "T12_18gp12", cells)
    assert (o1["date"].to_numpy() == o0["date"].to_numpy()).all() and (e1["date"].to_numpy() == e0["date"].to_numpy()).all()
    assert m1["n_val"] == m0["n_val"] and m1["n_test"] == m0["n_test"]


def test_ticker_not_in_list_unchanged(cells, monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, {("BBB", 5): X.SPEC[("BBB", 5)]})
    df = Y.panel()
    assert same(final(df, "T12_18gp12_d", cells, "AAA"), final(df, "T12_18gp12", cells, "AAA"))  # бумаги нет в списке
    assert same(tune(df, "T18gp12_5d", cells, "AAA"), tune(df, "T18gp12_5", cells, "AAA"))
    assert not same(final(df, "T12_18gp12_d", cells, "BBB"), final(df, "T12_18gp12", cells, "BBB"))


def test_other_ticker_and_other_horizon_cells(cells):
    df = Y.panel()
    a5 = final(df, "T12_18gp12_d", cells, "AAA")[1]  # у AAA пары h5 (6 дней мая 2015) есть, у h1 и h22 — нет
    assert a5["n_train_final"] == final(df, "T12_18gp12", cells, "AAA")[1]["n_train_final"] - 6
    assert same(final(df, "T12_18gp12_d", cells, "AAA", h=22), final(df, "T12_18gp12", cells, "AAA", h=22))
    for h in (1, 22):  # BBB h1 и h22: исключаются только пары своего горизонта
        o = Y.oracle21(df, "BBB", h, 2018, Y.SEL, H.GRID[0], 4, X.excl_dates(X.SPEC, "BBB", h))
        out, meta, _ = final(df, "T12_18gp12_d", cells, "BBB", h)
        np.testing.assert_allclose(out["yhat"], T12.pick(o["pred"], out["date"]), atol=1e-5)
        assert o["n_ex"] == 6


def test_patch_is_temporary_and_restored_after_error(cells):
    orig = C14._setup
    with C.patched():
        assert C14._setup is not orig
    assert C14._setup is orig
    with pytest.raises(KeyError):
        C.final_cell(Y.panel(), "нет_такой", "BBB", 5, 2018, T12.COLS, H.GRID, 0, 4, 1, True, cells)
    assert C14._setup is orig


def test_base_stage_unaffected_inside_patched_context(cells, monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, X.SPEC)
    df = Y.panel()
    a = final(df, "T12_18gp12", cells)
    with C.patched():
        b = C14.final_cell(df, "T12_18gp12", "BBB", 5, 2018, T12.COLS, H.GRID, 0, 4, 1, True, cells)
    assert same(a, b)  # st14-ступень внутри подмены считается прежним кодом (без исключения)


def test_run_stage_cell_multi_uses_own_source_and_marks_excl(cells):
    for y, q in ((2017, K.const_q(1.0, 5.0)), (2018, K.const_q(3.0, 2.0))):
        K.write_source(cells, "T18gp12_5d", 5, y, q)
        K.write_source(cells, "T18gp12_5", 5, y, K.const_q(5.0, 1.0))
    _, meta, _ = C.run_stage_cell(Y.panel(), "T12_18gp12_d", "BBB", 5, 2018, T12.COLS, H.GRID, 1, cells, True)
    assert (meta["point"], meta["source"], meta["anchors"], meta["excl"]) == (0, "T18gp12_5d", [2017, 2018], "PARY") and meta["qlike_val_mean_years"] == pytest.approx(2.0)
    _, m0, _ = C14.run_stage_cell(Y.panel(), "T12_18gp12", "BBB", 5, 2018, T12.COLS, H.GRID, 1, cells, True)
    assert m0["source"] == "T18gp12_5" and m0["point"] == 1  # база читает свои кривые


def test_all_rows_excluded_is_error(cells, monkeypatch, tmp_path):
    allrows = {("BBB", 5): X.days("2014-06-09", 1000)}
    use(monkeypatch, tmp_path, allrows)
    with pytest.raises(ValueError):
        final(Y.panel(), "T12_18gp12_d", cells)
