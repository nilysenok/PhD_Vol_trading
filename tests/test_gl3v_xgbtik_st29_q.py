"""st29 (К9-Л2), связь q (reg:gamma): метка — RV цели, base_margin — ln опоры (по ряду из файла), строки RV ≤ 0 и без опоры в обучение и валидацию не входят, кривая — QLIKE, хранимый ŷ — ln прогноза.
Мутанты (каждый пойман): метка — логарифм вместо RV; base_margin без логарифма (прогноз f вместо ln f); строка RV ≤ 0 в обучении; в обучение попала строка с целью в прогнозном году."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from test_gl3v_xgbtik_st29_helpers import COLS, GRID, NS, Spy, patch_setup, ryad_f, world  # noqa: F401  (фикстура world)

from models_v2.gl3v.xgbtik import cell, consts, st29_cell as C

H5, YEAR, SHIFT = 5, 2018, 0.7
STAGE = "T26kq12_5"


@pytest.fixture
def full(world):
    return world.full[("q", H5)].copy()


def run_final(full, **kw):
    return C.final_cell(full, STAGE, "BBB", H5, YEAR, COLS, GRID, 1, NS[1], 1, True)


def independent(world, spy):
    """Для каждого обучающего батча: метка = RV цели панели, base_margin = ln f ряда опоры (независимо от `prepare`)."""
    p, f = world.panel.set_index(["ticker", "date"])[f"y{H5}"], ryad_f(world, H5)
    ok = True
    for r in spy.labeled():
        idx = pd.MultiIndex.from_frame(r.keys)
        ok &= bool(np.array_equal(r.label, p.reindex(idx).to_numpy())) and bool(np.allclose(r.bm, np.log(f.reindex(idx).to_numpy()), rtol=0, atol=1e-12))
    return ok and bool(spy.labeled())


def test_label_is_rv_and_base_margin_is_ln_opora(world, full, monkeypatch):
    spy = Spy(monkeypatch, H5)
    run_final(full)
    assert independent(world, spy) and all((r.label > 0).all() for r in spy.labeled())
    for r in spy.rec:  # и батчи без метки (прогноз, валидация) идут с ln f
        assert np.allclose(r.bm, np.log(ryad_f(world, H5).reindex(pd.MultiIndex.from_frame(r.keys)).to_numpy()), rtol=0, atol=1e-12)


def test_mutant_label_is_log_instead_of_rv_is_caught(world, full, monkeypatch):
    patch_setup(monkeypatch, lambda c: (setattr(c, "lab", c.y), c)[1])
    spy = Spy(monkeypatch, H5)
    with pytest.raises(xgb.core.XGBoostError):  # логарифм меньше нуля: reg:gamma метку отвергает; без этого ловит независимая сверка
        run_final(full)
    assert not independent(world, spy)


def test_mutant_base_margin_without_log_is_caught(world, full, monkeypatch):
    f = full.copy()
    f["bm"] = np.exp(f["opora"])  # опора f вместо ln f
    spy = Spy(monkeypatch, H5)
    run_final(f)
    assert not independent(world, spy)


def test_rows_rv_le_zero_and_no_opora_not_in_train_or_val(full):
    f = full.copy()
    bad = (f["ticker"] == "BBB") & (f["date"] == pd.Timestamp("2017-03-14"))
    nop = (f["ticker"] == "BBB") & (f["date"] == pd.Timestamp("2017-03-15"))
    f.loc[bad, f"y{H5}"] = 0.0
    f.loc[nop, ["opora", "bm"]] = np.nan
    c = C.setup(f, "BBB", H5, YEAR, "q", COLS)
    i_bad, i_nop = np.flatnonzero(c.df["date"] == pd.Timestamp("2017-03-14"))[0], np.flatnonzero(c.df["date"] == pd.Timestamp("2017-03-15"))[0]
    assert c.m["final_train"][i_bad] and c.m["final_train"][i_nop]  # окно по датам их содержит…
    assert not c.fin[i_bad] and not c.fin[i_nop] and not c.tr[i_bad] and not c.va[i_bad]  # …а в обучение они не входят
    assert (c.rv[c.tr | c.va | c.fin] > 0).all() and not np.isnan(c.bm[c.tr | c.va | c.fin]).any()
    cc = C.setup(f, "BBB", H5, YEAR, "c", COLS)  # у связи c строка RV = 0 остаётся (ln(RV + EPS) определён), без опоры — нет
    assert cc.fin[i_bad] and not cc.fin[i_nop]


def test_mutant_row_rv_zero_in_q_training_is_caught(full, monkeypatch):
    f = full.copy()
    f.loc[(f["ticker"] == "BBB") & (f["date"] == pd.Timestamp("2017-03-14")), f"y{H5}"] = 0.0
    final_ok = run_final(f)  # боевая настройка: строка отброшена, gamma не падает
    assert len(final_ok[0]) > 0

    def keep_zero(c):
        c.fin = c.m["final_train"] & c.df["opora"].notna().to_numpy()
        return c

    patch_setup(monkeypatch, keep_zero)
    with pytest.raises(xgb.core.XGBoostError, match="positive"):
        run_final(f)


def test_q_cell_finds_constant_shift_and_stores_ln_forecast(world, full):
    f = full.copy()
    ok = f["opora"].notna() & f[f"y{H5}"].notna()
    f.loc[ok, f"y{H5}"] = np.exp(f.loc[ok, "opora"] + SHIFT)  # RV цели = опора · e^0,7 без шума
    rows, meta, res = C.tune_cell(f, STAGE, "BBB", H5, YEAR, COLS, [GRID[1]], 1, (150, 300), True)  # мало деревьев (2, 4) при шаге 0,09 до поправки 0,7 не дошли бы
    base = np.log(ryad_f(world, H5).reindex(pd.MultiIndex.from_frame(rows[["ticker", "date"]])).to_numpy())
    assert np.abs(rows["yhat"].to_numpy() - base - SHIFT).max() < 0.1 and meta["link"] == "q" and meta["opora"] == "k" and meta["no_train"] is False
    # прогноз хранится в шкале логарифма: exp(yhat) — уровень RV (рядом с RV цели), а не логарифм
    k = rows["rv"].notna()
    assert 0.5 < (np.exp(rows.loc[k, "yhat"]) / rows.loc[k, "rv"]).median() < 2.0


def test_curve_is_qlike_of_stored_scale(full):
    rows, meta, res = C.tune_cell(full, STAGE, "BBB", H5, YEAR, COLS, GRID, 1, NS, True)
    r = res["rv"].to_numpy() / np.exp(res["yhat"].to_numpy())  # остатки валидации: независимый QLIKE по ln-прогнозу
    assert abs(float(np.mean(r - np.log(r) - 1.0)) - meta["qlike_val_best"]) < 1e-9
    assert meta["qlike_val_best"] == min(q for _, _, q in meta["qlike_val"]) and abs(meta["qlike_val_best"] - cell._qlike(res["rv"].to_numpy(), res["yhat"].to_numpy())) < 1e-12


def test_mutant_target_in_forecast_year_in_training_is_caught(full, monkeypatch):
    def leak(c):
        c.fin = c.fin | (c.m["test"] & c.df["opora"].notna().to_numpy() & np.isfinite(c.rv) & (c.rv > 0))
        return c

    spy = Spy(monkeypatch, H5)
    run_final(full)
    jy = pd.Timestamp(year=YEAR, month=1, day=1)
    assert all((r.tp < jy).all() for r in spy.labeled())  # боевая ячейка: цель обучающей строки закрыта до 01.01.Y
    spy2 = Spy(monkeypatch, H5)
    patch_setup(monkeypatch, leak)
    run_final(full)
    assert not all((r.tp < jy).all() for r in spy2.labeled())


def test_stored_columns_match_prior_readers(full):
    rows, meta, _ = C.zero_cell(full, "T26k_0", "BBB", H5, YEAR)
    assert list(rows.columns) == ["ticker", "date", "tdate", "rv", "y", "yhat", "s2_tr", "s2_val"] and consts.EPS > 0 and meta["no_train"] is False
