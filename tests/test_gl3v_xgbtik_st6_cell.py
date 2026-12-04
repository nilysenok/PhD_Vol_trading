"""xgbtik st6: ячейка Т12/Т11 (известный ответ — независимый пересчёт xgboost), остатки валидации, пересчёт остатков прежних ступеней, форма Т2в; мутанты.

Мутанты (копии пакета; фрагмент не найден — тест падает): остатки/s²-вал по итоговой (внутривыборочной) модели; модель «без валидационного года» обучена
с ним; пересчёт остатков по итоговому обучению; общая точка Т12 без проверки якоря 2017 против T6_5a.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import xgboost as xgb

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, ocenka, store, windows
from models_v2.gl3v.xgbtik import st6_cell as C
from models_v2.gl3v.xgbtik import st6_forms, st6_ostatki as O, st6_stages as S
from models_v2.gl3v.xgbtik.consts import EPS, FIXED

COLS = ["rv_d", "rv_w", "rv_m"]
TK = list(data.TICKERS)
PT, N, H5, YEAR = 1, 4, 5, 2018


def panel(tickers=("AAA", "BBB", "CCC"), seed=7):
    return H.panel(tickers=tickers, seed=seed).rename(columns={"f0": "rv_d", "f1": "rv_w", "f2": "rv_m"})


def expected(df, ticker="BBB", pt=PT, n=N, year=YEAR):
    """Независимый пересчёт: итоговая модель, модель без валидационного года, остатки валидационного года (строки RV > 0)."""
    d = df[df["ticker"] == ticker]
    d = d[d["y5"].notna()].reset_index(drop=True)
    rv = d["y5"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(d["date"], d["tp5"], year, None)
    prm = {**FIXED, **H.GRID[pt], "max_depth": int(H.GRID[pt]["max_depth"]), "nthread": 1}

    def dm(mask, lab=None):
        return xgb.DMatrix(d.loc[mask, COLS].to_numpy(np.float32), label=lab, missing=np.nan)

    fin = xgb.train(prm, dm(m["final_train"], y[m["final_train"]]), n)
    val = xgb.train(prm, dm(m["tune_train"], y[m["tune_train"]]), n)
    yv = val.predict(dm(m["tune_val"]), iteration_range=(0, n))
    ok = rv[m["tune_val"]] > 0
    return {"yhat": fin.predict(dm(m["test"]), iteration_range=(0, n)), "resid": (y[m["tune_val"]] - yv)[ok],
            "dates_val": d.loc[m["tune_val"], "date"], "tdates_val": d.loc[m["tune_val"], "tp5"]}


def check_cell(out, meta, res, exp):
    np.testing.assert_allclose(out["yhat"].to_numpy(dtype=float), exp["yhat"], rtol=0, atol=2e-6)
    r = (res["y"] - res["yhat"]).to_numpy(dtype=float)[(res["rv"] > 0).to_numpy()]
    np.testing.assert_allclose(r, exp["resid"], rtol=0, atol=2e-5)
    assert meta["s2_val"] == pytest.approx(float(np.var(exp["resid"], ddof=1)), rel=1e-4)


def test_final_cell_known_answer_and_validation_residuals():
    df = panel()
    out, meta, res = C.final_cell(df, "T12_a", "BBB", H5, YEAR, COLS, H.GRID, PT, N, 1, _test=True)
    exp = expected(df)
    check_cell(out, meta, res, exp)
    assert set(res["ticker"]) == {"BBB"} and res["date"].dt.year.eq(YEAR - 1).all() and (res["tdate"] < pd.Timestamp(f"{YEAR}-01-01")).all()
    assert set(out["ticker"]) == {"BBB"} and out["date"].dt.year.eq(YEAR).all() and meta["cols"] == COLS


CELL_MUT = {
    "resid_of_final_model": ("st6_cell.py", "yv = bv.predict(cell._dm(df[va], cols), iteration_range=(0, n))",
                             "yv = bst.predict(cell._dm(df[va], cols), iteration_range=(0, n))"),
    "val_model_with_val_year": ("st6_cell.py", "bv = cell._train(p, cell._dm(df[tr], cols, y[tr]), n, n_jobs)",
                                "bv = cell._train(p, cell._dm(df[fin], cols, y[fin]), n, n_jobs)"),
}


@pytest.mark.parametrize("name", list(CELL_MUT))
def test_cell_mutants_caught(tmp_path, name):
    df = panel()
    exp = expected(df)
    mod = H.mod(H.mutant(tmp_path, *CELL_MUT[name]), "st6_cell")
    out, meta, res = mod.final_cell(df, "T12_a", "BBB", H5, YEAR, COLS, H.GRID, PT, N, 1, _test=True)
    with pytest.raises(AssertionError):
        check_cell(out, meta, res, exp)


def save_cell(root, stage="T12_a", ticker="BBB", tamper=None, key="k1"):
    df = panel()
    out, meta, res = C.final_cell(df, stage, ticker, H5, YEAR, COLS, H.GRID, PT, N, 1, _test=True)
    meta = {**meta, "s2_val": meta["s2_val"] * (tamper or 1.0)}
    store.save(out, meta, key, root)
    return df, res


def test_recompute_equals_cell_residuals_and_checks_s2(tmp_path, monkeypatch):
    monkeypatch.setitem(consts.STAGES, "T12_a", ("OWN", False, None))
    root = tmp_path / "cells"
    df, res = save_cell(root)
    got = O.recompute(df, "T12_a", "BBB", H5, YEAR, COLS, root)
    pd.testing.assert_frame_equal(got, res)
    save_cell(root, tamper=1.5, key="k2")  # s²-вал ячейки не сходится с пересчётом — отказ, не молчаливая подмена
    with pytest.raises(AssertionError):
        O.recompute(df, "T12_a", "BBB", H5, YEAR, COLS, root)


def test_recompute_mutant_final_training_caught(tmp_path, monkeypatch):
    monkeypatch.setitem(consts.STAGES, "T12_a", ("OWN", False, None))
    root = tmp_path / "cells"
    df, res = save_cell(root)
    pkg = H.mutant(tmp_path, "st6_ostatki.py", 'm = windows.split(df["date"], df[f"tp{h}"], y, window)\n    tr, va = m["tune_train"], m["tune_val"]',
                   'm = windows.split(df["date"], df[f"tp{h}"], y, window)\n    tr, va = m["final_train"], m["tune_val"]')
    H.mod(pkg, "consts").STAGES["T12_a"] = ("OWN", False, None)  # у копии пакета свой словарь ступеней
    mod = H.mod(pkg, "st6_ostatki")
    try:
        got = mod.recompute(df, "T12_a", "BBB", H5, YEAR, COLS, root)
    except AssertionError:
        return
    assert not np.allclose(got["yhat"], res["yhat"], atol=1e-6)


def test_ostatki_store_rejects_stale_and_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(consts.STAGES, "T12_a", ("OWN", False, None))
    root = tmp_path / "cells"
    df, res = save_cell(root)
    assert not O.is_done("T12_a", "BBB", H5, YEAR, root)
    O.save(res, "T12_a", "BBB", H5, YEAR, root)
    assert O.is_done("T12_a", "BBB", H5, YEAR, root) and len(O.load("T12_a", "BBB", H5, [YEAR], root)[("BBB", YEAR)]) == len(res)
    save_cell(root, key="k_new")  # ячейка пересчитана с другим ключом — остатки устарели
    assert not O.is_done("T12_a", "BBB", H5, YEAR, root)
    with pytest.raises(FileNotFoundError):
        O.load("T12_a", "BBB", H5, [YEAR], root)
    with pytest.raises(FileNotFoundError):
        O.load("T12_a", "BBB", H5, [YEAR, YEAR + 1], root)


def write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body))


def setup_curves(root, stage="T12_a", best=(1, 4)):
    """T5a якорей 2017 и 2018, 17 бумаг, кривая с минимумом в `best`; json T6_5a якоря 2017 — с общей точкой (1, 4)."""
    for y in (2017, 2018):
        for t in TK:
            q = [[i, n, 0.5 if (i, n) == best else 1.0 + i + n / 10] for i in (0, 1) for n in (2, 4)]
            write(store.paths("T5a", t, H5, y, root)[1], {"stage": "T5a", "ticker": t, "h": H5, "year": y, "point": 0, "params": H.GRID[0],
                                                           "qlike_val": q, "n_val": 100, "key": f"k{y}{t}"})
    for t in TK:
        write(store.paths("T6_5a", t, H5, 2017, root)[1], {"stage": "T6_5a", "ticker": t, "h": H5, "year": 2017, "point": 1,
                                                            "n_estimators": 4, "params": H.GRID[1], "key": "x"})


def test_run_final_t12_uses_common_point_and_matches_t6_5a_on_2017(tmp_path):
    root = tmp_path / "cells"
    setup_curves(root)
    df = panel(tuple(TK))
    out, meta, res = C.run_final(df, "T12_a", "SBER", H5, 2017, COLS, H.GRID, 1, root, _test=True)
    assert (meta["point"], meta["n_estimators"], meta["anchors"]) == (1, 4, [2017]) and meta["k"] is None
    out2, meta2, _ = C.run_final(df, "T12_a", "SBER", H5, 2018, COLS, H.GRID, 1, root, _test=True)
    assert (meta2["point"], meta2["n_estimators"], meta2["anchors"]) == (1, 4, [2017, 2018]) and meta2["qlike_val_mean_years"] == pytest.approx(0.5)
    for t in TK:  # якорь 2017 обязан совпасть с T6_5a; иная общая точка T6_5a — отказ
        write(store.paths("T6_5a", t, H5, 2017, root)[1], {"stage": "T6_5a", "ticker": t, "h": H5, "year": 2017, "point": 0,
                                                            "n_estimators": 2, "params": H.GRID[0], "key": "x"})
    with pytest.raises(AssertionError):
        C.run_final(df, "T12_a", "SBER", H5, 2017, COLS, H.GRID, 1, root, _test=True)


def test_run_final_mutant_without_t6_5a_check_caught(tmp_path):
    root = tmp_path / "cells"
    setup_curves(root)
    for t in TK:
        write(store.paths("T6_5a", t, H5, 2017, root)[1], {"stage": "T6_5a", "ticker": t, "h": H5, "year": 2017, "point": 0,
                                                            "n_estimators": 2, "params": H.GRID[0], "key": "x"})
    mod = H.mod(H.mutant(tmp_path, "st6_cell.py", "if year == FIRST and ref is not None:", "if False:"), "st6_cell")
    mod.run_final(panel(tuple(TK)), "T12_a", "SBER", H5, 2017, COLS, H.GRID, 1, root, _test=True)  # мутант молчит там, где оригинал отказывает
    with pytest.raises(AssertionError):
        C.run_final(panel(tuple(TK)), "T12_a", "SBER", H5, 2017, COLS, H.GRID, 1, root, _test=True)


@pytest.fixture
def five():
    mods = [m for m in (ocenka,)]
    from models_v2.gl3v.xgbtik import otchet_metrika, otchet_popytki, otchet_tablicy
    mods += [otchet_metrika, otchet_popytki, otchet_tablicy]
    old = [m.FORMS for m in mods]
    st6_forms.enable()
    assert all(m.FORMS == st6_forms.FORMS5 for m in mods)
    yield
    for m, f in zip(mods, old):
        m.FORMS = f


def stage_files(root, resid):
    """Ступень XX: ячейки h5 якорей 2017, 2018 всех бумаг (по две строки прогноза) и остатки валидации resid[(бумага, якорь)] при yhat = 0."""
    for t in TK:
        for y in (2017, 2018):
            d = pd.to_datetime([f"{y}-03-01", f"{y}-03-02"])
            rows = pd.DataFrame({"ticker": t, "date": d, "tdate": d + pd.Timedelta(days=7), "rv": [1.0, 2.0], "y": np.log([1.0, 2.0]),
                                 "yhat": [0.3, -0.2], "s2_tr": [0.8, 0.4], "s2_val": [0.2, 0.6]})
            store.save(rows, {"stage": "XX", "ticker": t, "h": H5, "year": y}, f"key{t}{y}", root)
            r = resid[(t, y)]
            vd = pd.date_range(f"{y - 1}-01-10", periods=len(r))
            res = pd.DataFrame({"ticker": t, "date": vd, "tdate": vd, "rv": 1.0, "y": r, "yhat": 0.0})
            O.save(res, "XX", t, H5, y, root)


def test_t2v_form_known_answer_and_incomplete_residuals(tmp_path, monkeypatch, five):
    monkeypatch.setitem(consts.STAGES, "XX", ("OWN", False, None))
    root = tmp_path / "cells"
    rng = np.random.default_rng(5)
    resid = {(t, y): rng.normal(0, 0.2 + 0.05 * k + 0.1 * (y - 2017), 30) for k, t in enumerate(TK) for y in (2017, 2018)}
    stage_files(root, resid)
    rows = ocenka.read_stage("XX", H5, (2017, 2018), None, root)
    fr = ocenka.form_frames(rows)
    assert list(fr) == list(ocenka.FORMS) == ["exp", "T2a", "T2b", "T2p", "T2v"]
    for t in ("AFLT", "VTBR"):
        for y in (2017, 2018):
            x = np.concatenate([resid[(t, a)] for a in range(2017, y + 1)])
            sel = (rows["ticker"] == t) & (rows["date"].dt.year == y)
            exp = np.clip(np.exp(rows.loc[sel, "yhat"] + float(np.var(x, ddof=1)) / 2), EPS, None)
            np.testing.assert_allclose(fr["T2v"].loc[sel, "f"].to_numpy(), exp.to_numpy(), rtol=1e-12)
    assert not np.allclose(fr["T2v"]["f"], fr["T2b"]["f"])  # не Т2б: остатки всех якорей, а не одного года
    O.paths("XX", "SBER", H5, 2018, root)[1].unlink()  # неполные остатки: ступень «не готова», а не тихая NaN
    assert ocenka.read_stage("XX", H5, (2017, 2018), None, root) is None
    assert O.ready("XX", root)[0] < O.ready("XX", root)[1]


def test_forms_off_by_default_leaves_old_forms(tmp_path, monkeypatch):
    """Без enable() (прежние команды) read_stage/form_frames работают как раньше: без s2_v и без T2v."""
    st6_forms.enable()
    old = ocenka.FORMS
    try:
        ocenka.FORMS = ("exp", "T2a", "T2b")
        rows = pd.DataFrame({"date": pd.to_datetime(["2018-03-01"]), "ticker": "SBER", "rv": [1.0], "yhat": [0.3], "s2_tr": [0.8], "s2_val": [0.2]})
        assert list(ocenka.form_frames(rows)) == ["exp", "T2a", "T2b"]
    finally:
        ocenka.FORMS = old
