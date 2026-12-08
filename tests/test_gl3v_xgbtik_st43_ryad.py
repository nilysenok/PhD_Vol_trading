"""ЗК-Л2 (st43_ryad): ряд и потери опоры без деревьев на синтетике с известным ответом; мутанты «опора с деревьями вместо без», «2019 по году цели», «f_dev не в лучшей по dev форме» пойманы."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st38_ryad import ROWS, S2O, TP_RV, cells

from models_v2.gl3v.xgbtik import st38_ryad as R, st43_ryad as O, st43_ryady as Y

D = pd.Timestamp


def version_series(form="T2a") -> pd.DataFrame:
    s = R.make_series(cells(4), cells(5), form, TP_RV)
    extra = s.iloc[[0]].copy()  # прогноз 28.12.2018, цель 04.01.2019: год даты 2018, год цели 2019
    extra[["date", "tp"]] = [D("2018-12-28"), D("2019-01-04")]
    extra["step"] = 2018
    return pd.concat([s, extra], ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


def contract(frames: dict, s: pd.DataFrame, form: str = "T2a") -> None:
    """Известный ответ: f опоры = её прогноз в форме версии (не прогноз версии); потери и срез 2019 по ДАТЕ прогноза; любое нарушение — AssertionError."""
    o, L = frames["series"], frames["loss"]
    assert list(o.columns) == O.OPORA_COLS and len(o) == len(s) == 7
    assert (o["f"].to_numpy() == s["opora"].to_numpy()).all() and not (o["f"].to_numpy() == s["f"].to_numpy()).all()
    c = {"T2a": 0.5, "exp": 0.0, "T2v": 1.5}[form] * S2O
    exp = sorted([(r[0], r[1], math.exp(r[5] + c)) for r in ROWS] + [("A", "2018-12-28", math.exp(ROWS[0][5] + c))])
    np.testing.assert_allclose(o["f"], [e[2] for e in exp], rtol=1e-14)
    assert o["repl"].tolist() == s["repl"].tolist()
    assert list(L.columns) == O.OPORA_COLS + R.LOSS_EXTRA and np.isnan(L["loss"].iloc[3])  # rv = 0 (20.05.2020): потеря пуста
    r = L["rv"] / L["f"]
    ok = L["rv"] > 0
    np.testing.assert_allclose(L["loss"][ok], (r - np.log(r) - 1)[ok], rtol=1e-13)
    t = frames["t19"]
    assert set(t["date"].dt.year) == {2019} and len(t) == 3 and set(t["rol"]) == {"test2019"}, "строка с датой 2018 и целью 2019 в тест 2019 не входит"


def frames_of(form="T2a") -> tuple:
    s = version_series(form)
    fr = Y.opora_frames(s, 1)
    return {"series": fr["OPORA_LOGHAR_h1"], "loss": fr["OPORA_LOGHAR_POTERI_full_h1"], "t19": fr["OPORA_LOGHAR_POTERI_T2019_h1"]}, s


@pytest.mark.parametrize("form", ["T2a", "exp", "T2v"])
def test_known_answer(form):
    fr, s = frames_of(form)
    contract(fr, s, form)


def test_m17_known_value():
    fr, s = frames_of()
    L = fr["loss"]
    a = L[L["v_m17"]].groupby("ticker")["loss"].mean().mean()
    assert abs(R.m17(L, "A") - a) < 1e-14 and R.m17(L, "A") != R.m17(R.make_losses(s), "A"), "М17 опоры считается по f опоры"


def test_f_dev_column_and_form():
    base = R.make_series(cells(4), cells(5), "T2a", TP_RV)
    d = Y.f_dev_of(cells(5), TP_RV, "T2v", "T2a")
    assert Y.f_dev_of(cells(5), TP_RV, "T2a", "T2a") is None
    with pytest.raises(ValueError):
        O.opora_series(base, d[:-1])  # длина не равна длине ряда
    o = O.opora_series(base, d)
    assert o.columns.tolist() == O.OPORA_COLS + ["f_dev"] and O.dev_frame_ok(o["f_dev"], o["f"])
    np.testing.assert_allclose(o["f_dev"], R.apply_form(cells(5).sort_values(["ticker", "date"]).reset_index(drop=True), "T2v"), rtol=1e-14)
    assert not O.dev_frame_ok(o["f"], o["f"]) and "f_dev" not in O.opora_losses(o).columns


def test_mutant_opora_with_trees(monkeypatch):
    good = O.opora_series

    def bad(series, f_dev=None):  # f = прогноз версии (с деревьями) вместо опоры
        return good(series.assign(opora=series["f"]), f_dev)
    monkeypatch.setattr(O, "opora_series", bad)
    fr, s = frames_of()
    with pytest.raises(AssertionError):
        contract(fr, s)


def test_mutant_t19_by_target_year(monkeypatch):
    def bad(frame, year=R.TEST_YEAR, rol=None):  # год по дате цели
        d = frame[frame["tp"].dt.year == year].reset_index(drop=True)
        return d.assign(rol=rol) if rol else d
    monkeypatch.setattr(O, "year_slice", bad)
    fr, s = frames_of()
    with pytest.raises(AssertionError):
        contract(fr, s)


def test_mutant_f_dev_in_version_form(monkeypatch):
    """`opora_check` на синтетике: верный f_dev (форма T2v) — нарушений нет; f_dev в форме версии — нарушение названо."""
    monkeypatch.setattr(Y, "N_EXPECT", 6)
    base = R.make_series(cells(4), cells(5), "T2a", TP_RV)
    k_s = O.opora_series(base)
    k_l = O.opora_losses(k_s)
    good_dev = Y.f_dev_of(cells(5), TP_RV, "T2v", "T2a")
    a_dev = R.m17(O.opora_losses(k_s.assign(f=good_dev)), "A")
    t19 = R.m17(R.year_slice(k_l, 2019))
    monkeypatch.setattr(Y, "K14_PUB", {1: (round(R.m17(k_l, "A"), 6), round(R.m17(k_l, "B"), 6))})

    def vk(h, okno, ryad="опора"):  # VKLAD.csv синтетики: числа самой опоры
        return a_dev if ryad == "опора*" else R.m17(k_l, "A") if okno == "full" else t19
    ok, _ = Y.opora_check({"XGB_BAZA_h1": base, **Y.opora_frames(base, 1, good_dev)}, 1, k_s, k_l, vk)
    assert ok == []
    same = Y.opora_frames(base, 1, k_s["f"].to_numpy())  # f_dev в форме версии: столбец не нужен
    bad, _ = Y.opora_check({"XGB_BAZA_h1": base, **same}, 1, k_s, k_l, vk)
    assert any("f_dev не отличается" in b for b in bad)
