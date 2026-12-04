"""xgbtik st7 (Т13): мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает).

Каждый мутант запускается на данных, где верная ячейка точна (шум-0) или где коэффициенты известны независимым МНК (дрейф по годам); поймано,
если результат неточен, не конечен, чужой по бумаге или ячейка упала. Мутанты: регрессия опоры с валидационным годом / с прогнозным годом;
опора чужой бумаги и общая по всем бумагам; опора не подана при прогнозе / в кривую валидации / в s²-вал / в s²-обуч; регрессия на уровнях вместо
логарифмов (признаки и цель); x ≤ 0 и inf не исключены (−inf); будущий якорь в общем выборе по прошлым валидациям.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st7_cell as M

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import store

CELL, HAR = "st7_cell.py", "st7_har.py"
TUNE_ZERO = {
    "tune_fit_with_val_year": (CELL, "btr, c_tr, f_tr = _base(df, y, tr)\n    bfin, c_fin, f_fin = _base(df, y, fin)\n    dtr, dva",
                               "btr, c_tr, f_tr = _base(df, y, tr | va)\n    bfin, c_fin, f_fin = _base(df, y, fin)\n    dtr, dva"),
    "tune_fit_with_forecast_year": (CELL, "bfin, c_fin, f_fin = _base(df, y, fin)\n    dtr, dva",
                                    "bfin, c_fin, f_fin = _base(df, y, fin | te)\n    dtr, dva"),
    "no_opora_at_predict": (CELL, "yhat = bst.predict(_mk(df, te, cols, bfin), iteration_range=(0, n))",
                            "yhat = bst.predict(_dm(df[te], cols), iteration_range=(0, n))"),
    "no_opora_in_s2_tr": (CELL, "bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n))",
                          "bst.predict(_dm(df[fin], cols), iteration_range=(0, n))"),
    "no_opora_in_val_curve": (CELL, "_mk(df, va, cols, btr)\n    curve", "_dm(df[va], cols)\n    curve"),
    "other_ticker": (CELL, 'df = panel[panel["ticker"] == ticker]', 'df = panel[panel["ticker"] == "AAA"]'),
    "pooled_all_tickers": (CELL, 'df = panel[panel["ticker"] == ticker]', "df = panel"),
    "levels_instead_of_logs": (HAR, "lx = np.log(np.where(ok[:, None], x, 1.0))", "lx = np.where(ok[:, None], x, 1.0)"),
    "target_in_levels": (CELL, "y = np.log(rv + EPS)", "y = rv"),
}


def run(tmp_path, kind, name):
    pkg = H.mutant(tmp_path, *TUNE_ZERO[name])
    cm = H.mod(pkg, "st7_cell")
    df = M.spanel()
    return {"tune": M.tune, "common": M.common, "zero": M.zero}[kind](df, cellmod=cm)


def caught(out, meta, ticker="BBB") -> bool:
    return not (set(out["ticker"]) == {ticker} and M.exact(out, meta))


def test_baseline_is_clean():  # без мутации те же проверки проходят
    for fn in (M.tune, M.common, M.zero):
        out, meta, _ = fn(M.spanel())
        assert not caught(out, meta)


@pytest.mark.parametrize("name", ["no_opora_at_predict", "no_opora_in_s2_tr", "no_opora_in_val_curve", "other_ticker", "pooled_all_tickers",
                                  "levels_instead_of_logs", "target_in_levels"])
def test_tune_mutants_caught(tmp_path, name):
    try:
        out, meta, _ = run(tmp_path, "tune", name)
    except (AssertionError, ValueError, np.linalg.LinAlgError, KeyError):
        return  # мутант упал сам — тоже поймано
    assert caught(out, meta), name


@pytest.mark.parametrize("name", ["other_ticker", "pooled_all_tickers", "levels_instead_of_logs", "target_in_levels"])
def test_zero_cell_mutants_caught(tmp_path, name):
    try:
        out, meta, _ = run(tmp_path, "zero", name)
    except (AssertionError, ValueError, np.linalg.LinAlgError, KeyError):
        return
    assert caught(out, meta), name


def test_common_mutant_no_opora_in_s2_val_caught(tmp_path):
    pkg = H.mutant(tmp_path, CELL, "yv = bv.predict(_mk(df, va, cols, btr), iteration_range=(0, n))",
                   "yv = bv.predict(_dm(df[va], cols), iteration_range=(0, n))")
    out, meta, _ = M.common(M.spanel(), cellmod=H.mod(pkg, "st7_cell"))
    assert caught(out, meta) and meta["s2_val"] > 1e-4


def test_common_mutant_no_opora_at_predict_caught(tmp_path):
    out, meta, _ = run(tmp_path, "common", "no_opora_at_predict")
    assert caught(out, meta)


def drift_coefs(cellmod, kind, year=2018):
    df = M.spanel(noise=0.1, drift=0.4, seed=11)
    _, meta, _ = (cellmod.tune_cell(df, "T13_a", "BBB", 5, year, M.COLS, H.GRID, 1, H.TEST_NS) if kind == "tune"
                  else cellmod.final_cell(df, "T6_13_a", "BBB", 5, year, M.COLS, H.GRID, 1, 4, 1, True))
    good = M.tune(df)[1] if kind == "tune" else M.common(df)[1]
    return meta, good


@pytest.mark.parametrize("name", ["tune_fit_with_val_year", "tune_fit_with_forecast_year"])
def test_window_mutants_change_tune_coefficients(tmp_path, name):
    cm = H.mod(H.mutant(tmp_path, *TUNE_ZERO[name]), "st7_cell")
    meta, good = drift_coefs(cm, "tune")
    key = "har_tune" if name == "tune_fit_with_val_year" else "har_final"
    assert not np.allclose(meta[key], good[key], atol=0.02), name  # тест известного ответа (brute) падает на таком отличии


@pytest.mark.parametrize("old,new,key", [
    ("btr, c_tr, f_tr = _base(df, y, tr)\n    bfin, c_fin, f_fin = _base(df, y, fin)\n    yhat, s2_tr = _final(df, cols, rv, y, fin, te, bfin, grid[pt]",
     "btr, c_tr, f_tr = _base(df, y, tr | va)\n    bfin, c_fin, f_fin = _base(df, y, fin)\n    yhat, s2_tr = _final(df, cols, rv, y, fin, te, bfin, grid[pt]", "har_tune"),
    ("bfin, c_fin, f_fin = _base(df, y, fin)\n    yhat, s2_tr = _final(df, cols, rv, y, fin, te, bfin, grid[pt]",
     "bfin, c_fin, f_fin = _base(df, y, fin | te)\n    yhat, s2_tr = _final(df, cols, rv, y, fin, te, bfin, grid[pt]", "har_final")])
def test_window_mutants_change_common_coefficients(tmp_path, old, new, key):
    cm = H.mod(H.mutant(tmp_path, CELL, old, new), "st7_cell")
    meta, good = drift_coefs(cm, "common")
    assert not np.allclose(meta[key], good[key], atol=0.02)


def test_zero_cell_fit_window_mutants(tmp_path):
    for old, new, key in (("btr, c_tr, f_tr = _base(df, y, tr)", "btr, c_tr, f_tr = _base(df, y, tr | va)", "har_tune"),
                          ("bfin, c_fin, f_fin = _base(df, y, fin)", "bfin, c_fin, f_fin = _base(df, y, fin | te)", "har_final")):
        cm = H.mod(H.mutant(tmp_path, CELL, old, new), "st7_cell")
        df = M.spanel(noise=0.1, drift=0.4, seed=11)
        assert not np.allclose(cm.zero_cell(df, "T13_0", "BBB", 5, 2018, M.COLS)[1][key], M.zero(df)[1][key], atol=0.02), key


def test_mutants_without_positivity_or_finiteness_are_caught(tmp_path):
    def dirty(d):
        d.loc[d.index[::7], "rv_d"] = 0.0
        d.loc[d.index[5::13], "rv_m"] = np.inf
        return d
    df = M.spanel(post=dirty)
    for old, new in (("& (x > 0).all(axis=1)", ""), ("np.isfinite(x).all(axis=1) & ", "")):
        hm = H.mod(H.mutant(tmp_path, HAR, old, new), "st7_har")
        d = df[df["ticker"] == "BBB"].reset_index(drop=True)
        with np.errstate(all="ignore"):
            try:
                coef = hm.fit(d, np.log(d["y5"].fillna(1.0).to_numpy()), d["y5"].notna().to_numpy())
                pred = hm.predict(d, coef, 0.0)
                bad = coef is None or not np.isfinite(coef).all() or not np.isfinite(pred).all()
            except (ValueError, np.linalg.LinAlgError):
                bad = True
        assert bad, (old, new)
    good = M.R.fit(d, np.log(d["y5"].fillna(1.0).to_numpy()), d["y5"].notna().to_numpy())
    assert np.isfinite(good).all() and np.isfinite(M.R.predict(d, good, 0.0)).all()


def write_source(root, stage, h, year, best_by_year):
    """Ячейки источника (17 бумаг) со стандартной кривой: у точки 0 потеря q0, у точки 1 — q1; json + пустой parquet."""
    q0, q1 = best_by_year[year]
    for t in data.TICKERS:
        pq, js = store.paths(stage, t, h, year, root)
        pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_bytes(b"")
        pt = 0 if q0 <= q1 else 1
        js.write_text(json.dumps({"stage": stage, "ticker": t, "h": h, "year": year, "point": pt, "params": H.GRID[pt], "n_val": 100,
                                  "key": f"k{year}", "qlike_val": [[0, 2, q0], [0, 4, q0], [1, 2, q1], [1, 4, q1]]}))


QS = {2017: (1.0, 2.0), 2018: (1.0, 2.0), 2019: (3.0, 0.1), 2020: (0.0, 5.0)}


def test_multi_pick_uses_only_anchors_up_to_year(tmp_path):
    for y in QS:
        write_source(tmp_path, "T13_5a", 5, y, QS)
    pick = M.C.pick_multi
    for year, want in ((2018, 0), (2019, 1)):
        per = M.C.load_per_year("T13_5a", 5, year, H.GRID, tmp_path)
        assert sorted(per) == list(range(2017, year + 1)) and per[year]["n_val"] == 100 * 17
        assert pick(per)[0] == want, year  # 2019: средний QLIKE точки 1 (1,37) < точки 0 (1,67); будущий 2020 не участвует
    for year, old in ((2019, "range(2017, year + 1)"),):
        cm = H.mod(H.mutant(tmp_path / "m", CELL, old, "range(2017, year + 2)"), "st7_cell")
        per = cm.load_per_year("T13_5a", 5, year, H.GRID, tmp_path)
        assert sorted(per) != list(range(2017, year + 1)) and pick(per)[0] != 1  # мутант заглядывает в 2020 и меняет выбор
