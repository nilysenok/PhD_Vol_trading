"""Круг 12 (Z19, К15): слой Ин — дни пересмотра индекса. Известные ответы: фильтр событий (типы, даты не позже 03.02.2026), tp «в дне события» (E и предыдущая торговая дата; выходной E), своя и общая ячейки, бумага со своим событием не в общей,
объявление после d; контроль (сдвиг на 30 торговых дат); мутация (д) — событие с `data_obyavleniya` > d входит в ячейку."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import pravila_in as PIN

CAL = pd.bdate_range("2019-03-01", "2019-04-30").to_numpy("datetime64[ns]")  # 2019-03-22 — пятница
SOB = pd.DataFrame([
    dict(ticker="*", tip="imoex_peresmotr", data_obyavleniya=pd.Timestamp("2019-03-01"), data_sobytiya=pd.Timestamp("2019-03-22")),
    dict(ticker="A", tip="imoex_free_float", data_obyavleniya=pd.Timestamp("2019-03-01"), data_sobytiya=pd.Timestamp("2019-03-22")),
    dict(ticker="B", tip="imoex_iskluchenie", data_obyavleniya=pd.Timestamp("2019-03-20"), data_sobytiya=pd.Timestamp("2019-03-23")),  # суббота
])


def yach(tick, d, tp, sob=SOB, sdvig=0):
    return PIN.yach_in(tick, np.array(d, "datetime64[ns]"), np.array(tp, "datetime64[ns]"), sob, CAL, sdvig)


def test_zagruzit_tipy_i_daty_ne_pozzhe_03_02_2026(tmp_path):
    f = tmp_path / "e.csv"
    f.write_text("ticker,tip,data_obyavleniya,data_sobytiya,istochnik\n"
                 "*,imoex_peresmotr,2025-12-05,2025-12-19,x\nA,imoex_free_float,2026-01-20,2026-02-03,x\nA,imoex_free_float,2026-01-20,2026-02-20,x\n"
                 "B,imoex_iskluchenie,2026-02-10,2026-02-27,x\n*,cbr_zasedanie_klyuchevaya_stavka,2025-01-01,2025-01-01,x\nC,imoex_vklyuchenie,2019-03-01,2019-03-22,x\nC,imoex_vklyuchenie,2019-03-01,2019-03-22,x\n")
    e = PIN.zagruzit(f)
    assert sorted(zip(e["ticker"], e["tip"], e["data_sobytiya"].dt.strftime("%Y-%m-%d"))) == [("*", "imoex_peresmotr", "2025-12-19"), ("A", "imoex_free_float", "2026-02-03"), ("C", "imoex_vklyuchenie", "2019-03-22")]
    assert PIN.GRANICA == pd.Timestamp("2026-02-03")
    r = PIN.zagruzit()
    assert (r["data_sobytiya"] <= PIN.GRANICA).all() and (r["data_obyavleniya"] <= PIN.GRANICA).all() and set(r["tip"]) <= set(PIN.SVOI) | {PIN.OBSHCHEE}  # настоящий файл


def test_daty_sobytiya_den_sobytiya_i_predydushchaya_torgovaya():
    f = lambda e: [str(x)[:10] for x in PIN.daty_sobytiya(e, CAL)]  # noqa: E731
    assert f("2019-03-22") == ["2019-03-22", "2019-03-21"]
    assert f("2019-03-23") == ["2019-03-22"]  # суббота: только предыдущая торговая дата
    assert f("2019-03-01") == ["2019-03-01"]  # первая дата календаря: предыдущей нет


def test_svoya_obshchaya_i_obyavlenie_posle_d():
    d, tp = ["2019-03-20"] * 6, ["2019-03-21", "2019-03-22", "2019-03-25", "2019-03-22", "2019-03-22", "2019-03-21"]
    # A: свой free_float 21 и 22 марта; C: общая; B: событие объявлено 20.03 (≤ d), tp = 22 марта (предыдущая торговая дата до субботы 23-го)
    np.testing.assert_array_equal(yach(["A", "A", "A", "C", "B", "C"], d, tp), [1, 1, 0, 2, 1, 2])
    # то же при d = 19.03: событие B объявлено 20.03 > d — не входит; его строка попадает в общую ячейку (peresmotr известно с 01.03)
    np.testing.assert_array_equal(yach(["B"], ["2019-03-19"], ["2019-03-22"]), [2])
    assert yach(["A"], ["2019-02-28"], ["2019-03-22"])[0] == 0  # объявление 01.03 позже d = 28.02


def test_bumaga_so_svoim_sobytiem_ne_v_obshchej():
    assert yach(["A", "C"], ["2019-03-20"] * 2, ["2019-03-22"] * 2).tolist() == [1, 2]


def test_kontrol_sdvig_30_torgovyh_dat():
    cal = pd.bdate_range("2019-01-01", periods=120).to_numpy("datetime64[ns]")
    sob = pd.DataFrame([dict(ticker="*", tip="imoex_peresmotr", data_obyavleniya=pd.Timestamp("2019-01-01"), data_sobytiya=pd.Timestamp(cal[40]))])
    tp, d = cal[[40, 39, 70, 69, 71]], cal[[100] * 5]
    nast = PIN.yach_in(["C"] * 5, d, tp, sob, cal)
    kont = PIN.yach_in(["C"] * 5, d, tp, sob, cal, PIN.SDVIG_KONTROL)
    assert PIN.SDVIG_KONTROL == 30
    np.testing.assert_array_equal(nast, [2, 2, 0, 0, 0])  # tp = E и предыдущая торговая дата
    np.testing.assert_array_equal(kont, [0, 0, 2, 2, 0])  # событие «на +30 торговых дат»: E + 30 и (E − 1) + 30


def test_mutaciya_d_sobytie_obyavlennoe_posle_d_lovitsya(monkeypatch):
    tick, d, tp = ["B"], ["2019-03-19"], ["2019-03-22"]
    nastoyashchee = yach(tick, d, tp)[0]  # B: свой tp в субботу — объявление 20.03 > d = 19.03 — своей ячейки нет, строка в общей
    assert nastoyashchee == 2
    with monkeypatch.context() as mp:
        mp.setattr(PIN, "izvestno", lambda o, dd: np.asarray(o, "datetime64[ns]") <= np.asarray(dd, "datetime64[ns]") + np.timedelta64(40, "D"))
        assert yach(tick, d, tp)[0] == 1  # мутант: событие объявлено после d — своя ячейка (известный ответ нарушен)
