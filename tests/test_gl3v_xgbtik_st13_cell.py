"""xgbtik st13 (сверка X-017): ячейки T17o_5d / T12_17o_d — исключение задетых пар только из обучения; независимый пересчёт (`X.oracle_x`), побитное совпадение с T17o_5 / T12_17o при пустом списке.

Известный ответ: на синтетике у строк списка цель умножена на 1000, поэтому опора, деревья и s² заметно меняются, пока строки в обучении; ячейка с исключением обязана совпасть с пересчётом,
который их не видит. Строки валидации и прогноза (даты списка 2017 и 2018 при якоре 2018) остаются на месте. Пары чужой бумаги и чужого горизонта ячейку не меняют.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st12_helpers as T
import test_gl3v_xgbtik_st13_helpers as X

from models_v2.gl3v.xgbtik import st12_cell as C12, st13_cell as C13, st13_excl as E, st13_stages as S  # noqa: F401  (st13_cell подменяет _setup)

EMPTY: dict = {}
DEV = {"T17o_5d": "T17o_5", "T12_17o_d": "T12_17o"}


def use(monkeypatch, tmp_path, spec, name="PARY"):
    monkeypatch.setitem(E.LISTS, name, X.write_list(tmp_path / f"{name}.csv", spec))


def tune(df, stage, t="BBB", h=5, y=2018):
    return C12.tune_cell(df, stage, t, h, y, T.COLS, H.GRID, 1, H.TEST_NS)


def final(df, stage, t="BBB", h=5, y=2018, pt=0, n=4):
    return C12.final_cell(df, stage, t, h, y, T.COLS, H.GRID, pt, n, 1, True)


def same(a, b) -> bool:
    (ra, ma, ea), (rb, mb, eb) = a, b
    skip = {"stage", "seconds", "excl", "source"}  # имя ступени, время, пометка списка и имя источника — не результат
    return ra.equals(rb) and ea.equals(eb) and {k: v for k, v in ma.items() if k not in skip} == {k: v for k, v in mb.items() if k not in skip}


def test_empty_list_equals_t12_17o_bitwise_tune_and_final(monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, EMPTY)
    df = X.panel()
    assert same(tune(df, "T17o_5d"), tune(df, "T17o_5")) and same(final(df, "T12_17o_d"), final(df, "T12_17o"))
    assert same(tune(df, "T17o_5d", "AAA", 22, 2019), tune(df, "T17o_5", "AAA", 22, 2019))


def test_final_cell_with_exclusion_matches_independent_oracle(monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, X.SPEC)
    df = X.panel()
    out, meta, res = final(df, "T12_17o_d")
    ex = X.excl_dates(X.SPEC, "BBB", 5)
    pred, d, coef, fb, s2, n_ex = X.oracle_x(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, ex)
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    np.testing.assert_allclose(meta["har_final"], coef, atol=1e-8)
    assert meta["fallback_final"] == pytest.approx(fb) and meta["s2_tr"] == pytest.approx(s2, rel=1e-5) and n_ex == 13  # 8 дней 2015 и 5 дней марта 2017 (их цель раньше 2018): в итоговом обучении, в валидации якоря 2018 они остаются
    base = final(df, "T12_17o")
    assert meta["n_train_final"] == base[1]["n_train_final"] - n_ex and not np.allclose(meta["har_final"], base[1]["har_final"], atol=1e-3)
    assert not np.isclose(meta["s2_tr"], base[1]["s2_tr"], rtol=1e-3)  # s² без исключённых строк ≠ s² с ними
    pv, _, cv, _, _, n_v = X.oracle_x(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 4, ex)  # модель без года Y−1 (настройка): исключены 8 строк февраля 2015
    np.testing.assert_allclose(res["yhat"], T.pick(pv, res["date"]), atol=1e-5)
    np.testing.assert_allclose(meta["har_tune"], cv, atol=1e-8)
    assert n_v == 8 and meta["n_train_tune"] == base[1]["n_train_tune"] - 8


def test_tune_cell_with_exclusion_matches_oracle_and_curve_min(monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, X.SPEC)
    df = X.panel()
    out, meta, _ = tune(df, "T17o_5d")
    qs = [q for _, _, q in meta["qlike_val"]]
    assert len(qs) == len(H.GRID) * len(H.TEST_NS) and meta["qlike_val_best"] == min(qs)
    pred = X.oracle_x(df, "BBB", 5, 2018, T.TREE, H.GRID[meta["point"]], meta["n_estimators"], X.excl_dates(X.SPEC, "BBB", 5))[0]
    np.testing.assert_allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
    assert tune(df, "T17o_5")[1]["qlike_val"] != meta["qlike_val"]


def test_validation_and_forecast_rows_unchanged_even_if_listed(monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, X.SPEC)
    df = X.panel()
    (o1, m1, e1), (o0, m0, e0) = final(df, "T12_17o_d"), final(df, "T12_17o")
    assert (o1["date"].to_numpy() == o0["date"].to_numpy()).all() and (e1["date"].to_numpy() == e0["date"].to_numpy()).all()
    assert m1["n_val"] == m0["n_val"] and m1["n_test"] == m0["n_test"]
    listed = set(pd.to_datetime(X.SPEC[("BBB", 5)]))
    assert len(listed & set(o1["date"])) == 5 and len(listed & set(e1["date"])) == 5  # даты списка 2018 в прогнозе, 2017 в валидации — на месте


def test_pairs_of_other_ticker_and_other_horizon_do_not_change_cell(monkeypatch, tmp_path):
    spec = {("AAA", 5): X.days("2015-02-02", 8), ("BBB", 1): X.days("2015-02-02", 8), ("BBB", 22): X.days("2015-03-02", 8)}
    use(monkeypatch, tmp_path, spec)
    df = X.panel(spec)
    assert same(final(df, "T12_17o_d"), final(df, "T12_17o")) and same(tune(df, "T17o_5d"), tune(df, "T17o_5"))  # BBB h5: чужие пары ничего не меняют
    assert not same(final(df, "T12_17o_d", "AAA"), final(df, "T12_17o", "AAA"))  # а у своей бумаги — меняют
    assert not same(final(df, "T12_17o_d", "BBB", 1), final(df, "T12_17o", "BBB", 1))


def test_no_training_rows_left_is_error(monkeypatch, tmp_path):
    spec = {("BBB", 5): [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2014-06-09", "2020-12-31")]}
    use(monkeypatch, tmp_path, spec)
    with pytest.raises(ValueError):
        final(X.panel(), "T12_17o_d")


def test_names_not_in_st13_use_old_setup():
    df = X.panel()
    out, meta, _ = final(df, "T12_17o")  # прежняя ступень идёт прежней функцией: подмена `_setup` её не затрагивает
    assert meta["stage"] == "T12_17o" and len(out) > 0
