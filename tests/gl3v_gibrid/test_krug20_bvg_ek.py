"""Круг 20, часть В (Z46, К23): слой Эк (`pravila_ek`) — дни квартальной экспирации: фактические дни всех контрактов известны всегда, контракт RTS-3.22 — дата, объявленная последней до d (цепочка из `primechanie`), контроль +5 сессий,
день за концом календаря не прилипает к последней сессии. Синтетика с известным ответом и настоящий файл фактов."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ek as PE

T = pd.Timestamp
CAL = pd.bdate_range("2022-01-03", periods=200).to_numpy("datetime64[ns]")


def stroki(gor=25):
    r = [(CAL[j], CAL[j + h]) for j in range(len(CAL) - gor) for h in range(1, gor + 1)]
    return np.array([a for a, _ in r], "datetime64[ns]"), np.array([b for _, b in r], "datetime64[ns]")


def test_zagruzit_44_kontrakta_cepochka_rts_3_22_i_ostalnye_izvestny_vsegda():
    e = PE.zagruzit()
    assert len(e) == 47 and (e["vid"] == PE.VID).all()  # 44 контракта, у RTS-3.22 четыре даты цепочки вместо одной
    z = e[(e["data"] >= "2022-03-01") & (e["data"] <= "2022-03-31")][["data", "izv_s", "izv_do"]].reset_index(drop=True)
    assert [(a.strftime("%Y-%m-%d"), None if pd.isna(b) else b.strftime("%Y-%m-%d"), None if pd.isna(c) else c.strftime("%Y-%m-%d")) for a, b, c in z.itertuples(index=False)] == [
        ("2022-03-17", None, "2022-03-15"), ("2022-03-24", "2022-03-15", "2022-03-23"), ("2022-03-29", "2022-03-24", None), ("2022-03-30", "2022-03-23", "2022-03-24")]
    ost = e[~e["data"].between("2022-03-01", "2022-03-31")]
    assert len(ost) == 43 and ost["izv_s"].isna().all() and ost["izv_do"].isna().all()
    assert e["data"].max() == T("2025-12-18") and T("2015-09-15") in set(e["data"])  # фактические дни (15.09.2015 — прежнее 15-е число, не правило)


def test_cepochka_3_22_odna_data_izvestna_na_kazhdyj_d_i_eto_poslednyaya_ob_yavlennaya_do_d():
    d, tp = stroki()
    t = PE.zagruzit()
    t = t[t["data"].between("2022-03-01", "2022-03-31")]
    ozhid = [("2022-03-14", "2022-03-17"), ("2022-03-15", "2022-03-17"), ("2022-03-16", "2022-03-24"), ("2022-03-23", "2022-03-24"), ("2022-03-24", "2022-03-30"), ("2022-03-25", "2022-03-29"), ("2022-04-04", "2022-03-29")]
    for dd, kakaya in ozhid:
        izv = [x for x in t["data"] if (PE.PC.izvestno_publikaciya(t.loc[t["data"] == x, "izv_s"].iloc[0], np.datetime64(dd, "ns")) and PE.PC.izvestno_do(t.loc[t["data"] == x, "izv_do"].iloc[0], np.datetime64(dd, "ns")))]
        assert [x.strftime("%Y-%m-%d") for x in izv] == [kakaya], dd
    y = PE.yach_ek(d, tp, t, CAL)
    for dd, kakaya in [x for x in ozhid if x[0] < x[1]]:  # строка (d, tp = дата): ячейка 1 только для известной на d даты цепочки (17.03 и 30.03 — сессии синтетического календаря); даты не позже d строк не имеют
        r = (d == np.datetime64(dd, "ns"))
        assert {np.datetime_as_string(x, "D") for x in np.unique(tp[r & (y > 0)])} == {kakaya}, dd


def test_kontrol_5_sessij_vpered_i_konec_kalendarya_ne_prilipaet():
    d, tp = stroki()
    t = pd.DataFrame([(T(CAL[100]), PE.VID, pd.NaT, pd.NaT)], columns=["data", "vid", "izv_s", "izv_do"])
    y, yk = PE.yach_ek(d, tp, t, CAL), PE.yach_ek(d, tp, t, CAL, 5)
    np.testing.assert_array_equal(y > 0, tp == CAL[100])
    np.testing.assert_array_equal(yk > 0, tp == CAL[105])
    t2 = pd.DataFrame([(T(CAL[197]), PE.VID, pd.NaT, pd.NaT)], columns=t.columns)
    assert not PE.yach_ek(d, tp, t2, CAL, 5).any() and PE.yach_ek(d, tp, t2, CAL).any()  # 197 + 5 = 202 за концом календаря


@pytest.mark.parametrize("izm", ["perenos_pustoj", "data_ne_ta", "obyavlenie_ne_to"])
def test_cepochka_ne_stykuetsya_s_faktami_oshibka(tmp_path, izm):
    sh = "data,kontrakt,po_pravilu,pravilo_ist,fakt_ist1,fakt_ist2,perenos_obyavlen,podtv,primechanie\n"
    pr = "по правилу 3-й четверг = 2022-03-17; последний день сдвигался: 17.03->24.03 (новость биржи n1 от 2022-03-15 18:34) 24.03->29.03 (n2 от 2022-03-24 12:28); итог 2022-03-29"
    perenos, data = {"perenos_pustoj": ("2022-03-15", "2022-03-29"), "data_ne_ta": ("2022-03-15;2022-03-24", "2022-03-30"), "obyavlenie_ne_to": ("2022-03-15;2022-03-23", "2022-03-29")}[izm]
    f = tmp_path / "e.csv"
    f.write_text(sh + f"{data},RTS-3.22,0,u,u,u,{perenos},1,{pr}\n")
    with pytest.raises(ValueError):
        PE.zagruzit(f)
    ok = tmp_path / "ok.csv"
    ok.write_text(sh + f"2022-03-29,RTS-3.22,0,u,u,u,2022-03-15;2022-03-24,1,{pr}\n")
    assert len(PE.zagruzit(ok)) == 3  # правило, дата после первого объявления, итог
