"""xgbtik st13 (сверка X-017): мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает).

Мутант пойман, если итоговая ячейка T12_17o_d расходится с независимым пересчётом (`X.oracle_x`: прогноз, коэффициенты опоры, s² обучающей части, остатки валидации), или строки
прогноза / валидации отличаются от прежней ступени, или пары чужой бумаги / чужого горизонта меняют ячейку (должны быть побитно T12_17o), или ячейка упала.
Мутанты: исключение применено и к строкам валидации и прогноза; по дате цели вместо даты t; не того горизонта; пары у всех бумаг; s² посчитан с исключёнными строками;
исключены только из обучения настройки; только из итогового обучения; опора итоговой модели / настройки оценена с исключёнными строками. Для немутированного пакета проверка проходит.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st12_helpers as T
import test_gl3v_xgbtik_st13_helpers as X

import models_v2.gl3v.xgbtik as PKG

EXCL, CELL, ST7 = "st13_excl.py", "st13_cell.py", "st7_cell.py"
OTHER = {("AAA", 5): X.days("2015-02-02", 8), ("BBB", 1): X.days("2015-02-02", 8), ("BBB", 22): X.days("2015-03-02", 8)}
CAUGHT = (AssertionError, ValueError, KeyError, FloatingPointError, np.linalg.LinAlgError)
MASKS = '{**m, "tune_train": m["tune_train"] & ~ex, "final_train": m["final_train"] & ~ex}'


def _final(pkg, df, mp, tmp_path, spec, ticker="BBB"):
    c12, e = H.mod(pkg, "st12_cell"), H.mod(pkg, "st13_excl")
    H.mod(pkg, "st13_cell")  # подмена `_setup` в копии
    mp.setitem(e.LISTS, "PARY", X.write_list(tmp_path / "PARY.csv", spec))
    return c12.final_cell(df, "T12_17o_d", ticker, 5, 2018, T.COLS, H.GRID, 0, 4, 1, True), c12.final_cell(df, "T12_17o", ticker, 5, 2018, T.COLS, H.GRID, 0, 4, 1, True)


def differs(pkg, mp, tmp_path) -> bool:
    """True, если пакет ведёт себя иначе, чем обязано исключение (см. шапку); любая ошибка — тоже расхождение."""
    try:
        with np.errstate(all="ignore"):
            df = X.panel()
            (out, meta, res), (o0, m0, r0) = _final(pkg, df, mp, tmp_path, X.SPEC)
            ex = X.excl_dates(X.SPEC, "BBB", 5)
            pred, _, coef, _, s2, _ = X.oracle_x(df, "BBB", 5, 2018, T.TREE, H.GRID[0], 4, ex)
            pv, _, cv, _, _, _ = X.oracle_x(df, "BBB", 5, 2017, T.TREE, H.GRID[0], 4, ex)
            if not (out["date"].tolist() == o0["date"].tolist() and res["date"].tolist() == r0["date"].tolist()):
                return True  # строки прогноза или валидации изменились
            ok = (np.allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5) and np.allclose(meta["har_final"], coef, atol=1e-8) and np.allclose(meta["har_tune"], cv, atol=1e-8)
                  and np.isclose(meta["s2_tr"], s2, rtol=1e-5) and np.allclose(res["yhat"], T.pick(pv, res["date"]), atol=1e-5))
            spec = OTHER
            df2 = X.panel(spec)
            (out2, meta2, res2), (o3, m3, r3) = _final(pkg, df2, mp, tmp_path, spec)
            same = out2.equals(o3) and res2.equals(r3) and meta2["har_final"] == m3["har_final"] and meta2["s2_tr"] == m3["s2_tr"] and meta2["n_train_final"] == m3["n_train_final"]
        return not (ok and same)
    except CAUGHT:
        return True


def test_unmutated_package_passes(monkeypatch, tmp_path):
    assert not differs(PKG, monkeypatch, tmp_path)


MUTANTS = {
    "exclusion_also_on_validation_and_forecast": (EXCL, MASKS, MASKS[:-1] + ', "tune_val": m["tune_val"] & ~ex, "test": m["test"] & ~ex}'),
    "exclusion_by_target_date_not_t": (EXCL, 'day = df["date"].dt.strftime', 'day = df[f"tp{h}"].dt.strftime'),
    "exclusion_of_wrong_horizon": (EXCL, "if hh == h}", "if hh > 0}"),
    "pairs_of_every_ticker": (EXCL, "((t, d) in keys for t, d in zip", "(d in {k[1] for k in keys} for t, d in zip"),
    "s2_with_excluded_rows": (ST7, "    s2_tr = cell._var(rv[fin], y[fin], bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n)))",
                              '    fw = fin | (df["date"] < "2015-04-01").to_numpy()\n    s2_tr = cell._var(rv[fw], y[fw], bst.predict(_mk(df, fw, cols, bfin), iteration_range=(0, n)))'),
    "excluded_only_from_tune_training": (EXCL, '"final_train": m["final_train"] & ~ex}', '"final_train": m["final_train"]}'),
    "excluded_only_from_final_training": (EXCL, '"tune_train": m["tune_train"] & ~ex,', '"tune_train": m["tune_train"],'),
    "final_base_fitted_with_excluded_rows": (CELL, 'bfin=C._base(df, y, fin, sp["var"]))', 'bfin=C._base(df, y, fin | (df["date"] < "2015-04-01").to_numpy(), sp["var"]))'),
    "tune_base_fitted_with_excluded_rows": (CELL, 'btr=C._base(df, y, tr, sp["var"])', 'btr=C._base(df, y, tr | (df["date"] < "2015-04-01").to_numpy(), sp["var"])'),
}


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutants_caught(monkeypatch, tmp_path, name):
    f, old, new = MUTANTS[name]
    pkg = H.mutant(tmp_path, f, old, new)
    assert differs(pkg, monkeypatch, tmp_path), name
