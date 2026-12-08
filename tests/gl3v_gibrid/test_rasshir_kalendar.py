"""Календари, дивиденды (строгое / мягкое правило известности) и заседания по ставке Z04: известный ответ, подмена данных после d, мутации. Файлов и сети нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import rasshir_kalendar as KL

T = pd.Timestamp


def panel(dates, tps) -> pd.DataFrame:
    return pd.DataFrame({"ticker": "A", "date": pd.to_datetime(dates), "tp": pd.to_datetime(tps)})


def events(announce="2020-06-01", gap="2020-07-10", dps=10.0) -> pd.DataFrame:
    """Одно событие: объявлено 01.06, гэп 10.07; строгая дата известности — max(announce, реестр − 10 дней) = 25.06 (реестр 05.07)."""
    return pd.DataFrame({"ticker": ["A"], "dps": [dps], "announce_pit": [T(max(T(announce), T("2020-07-05") - pd.Timedelta(days=10)))], "gap": [T(gap)]})


def soft(ev):  # мягкое правило: только announce_pit
    return ev.assign(announce_pit=T("2020-06-01"))


CLOSE = pd.DataFrame({"ticker": "A", "date": pd.to_datetime(["2020-06-10", "2020-06-20", "2020-06-30", "2020-07-09"]), "close": [100.0] * 4})


def test_strogoe_pozzhe_myagkogo():
    p = panel(["2020-06-10", "2020-06-20", "2020-06-30"], ["2020-07-10"] * 3)
    s = KL.dividendy(p, events(), CLOSE)
    m = KL.dividendy(p, soft(events()), CLOSE)
    assert s["okno"].tolist() == [0.0, 0.0, 1.0]  # строгое: известно с 25.06
    assert m["okno"].tolist() == [1.0, 1.0, 1.0]  # мягкое: с 01.06


def test_g_i_g2_izvestnyj_otvet_i_okno():
    p = panel(["2020-06-30", "2020-07-09"], ["2020-07-10", "2020-07-10"])
    r = KL.dividendy(p, events(), CLOSE)
    g = np.log(1 - 10.0 / 100.0)
    assert r["g"].iloc[0] == pytest.approx(g) and r["g2"].iloc[0] == pytest.approx(g * g)
    assert r["gap_tp"].tolist() == [1.0, 1.0]
    dalshe = KL.dividendy(panel(["2020-06-30"], ["2020-07-09"]), events(), CLOSE)  # цель раньше гэпа: события в окне нет
    assert dalshe[["okno", "gap_tp", "g", "g2"]].iloc[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    posle = KL.dividendy(panel(["2020-07-10"], ["2020-07-13"]), events(), CLOSE)  # гэп уже прошёл (gap > d не выполняется)
    assert posle["okno"].iloc[0] == 0.0


def test_gap_vnutri_okna_ne_na_tp():
    r = KL.dividendy(panel(["2020-06-30"], ["2020-07-20"]), events(), CLOSE)  # окно h22: гэп внутри, не на tp
    assert r["okno"].iloc[0] == 1.0 and r["gap_tp"].iloc[0] == 0.0


def test_dividend_bez_czeny_dayot_nan_g_no_okno():
    r = KL.dividendy(panel(["2020-06-25"], ["2020-07-10"]), events(), CLOSE)  # цены на 25.06 нет
    assert r["okno"].iloc[0] == 1.0 and np.isnan(r["g"].iloc[0]) and r["g2"].iloc[0] == 0.0


def test_mutaciya_dividend_po_date_otsechki_bez_pravila_izvestnosti():
    p = panel(["2020-06-10", "2020-06-20"], ["2020-07-10"] * 2)
    chestno = KL.dividendy(p, events(), CLOSE)["okno"].sum()
    bez_pravila = KL.dividendy(p, events(), CLOSE, dostupno=lambda ev: pd.Series(T.min, index=ev.index))["okno"].sum()  # событие «известно» всегда
    assert chestno == 0.0 and bez_pravila == 2.0  # мутант видит дивиденд раньше, чем он объявлен


def test_dividendy_ne_zavisyat_ot_sobytij_izvestnyh_pozzhe_d():
    ev = pd.concat([events(), events(gap="2020-09-10").assign(announce_pit=T("2020-08-20"))], ignore_index=True)
    p = panel(["2020-06-10", "2020-06-30", "2020-07-08"], ["2020-09-15"] * 3)  # окно захватывает оба гэпа
    a = KL.dividendy(p, ev, CLOSE)
    b = KL.dividendy(p, ev[ev["announce_pit"] <= T("2020-07-08")], CLOSE)  # убраны события, известные позже D
    assert a.equals(b)


CBR = pd.DataFrame({"date": pd.to_datetime(["2020-03-20", "2020-07-24", "2020-04-10"]), "known_from": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-04-10"]), "vneplan": [0, 0, 1]})


def test_zasedaniya_okno_i_dni_do():
    r = KL.zasedaniya(panel(["2020-03-19", "2020-03-20", "2020-07-20"], ["2020-03-20", "2020-03-27", "2020-07-27"]), CBR)
    assert r["cbr_okno"].tolist() == [1.0, 0.0, 1.0]  # заседание в (d, tp]: 20.03 попадает при d = 19.03, при d = 20.03 уже нет
    assert r["cbr_dni_do"].tolist() == [1.0, 126.0, 4.0]  # d = 20.03: внеплановое 10.04 ещё неизвестно, ближайшее известное — плановое 24.07 (126 дней)


def test_vneplanovoe_ne_vidno_vpered():
    p = panel(["2020-04-01"], ["2020-04-15"])  # внеплановое 10.04 внутри окна, но известно только с 10.04
    assert KL.zasedaniya(p, CBR)["cbr_okno"].iloc[0] == 0.0
    assert KL.zasedaniya(panel(["2020-04-10"], ["2020-04-15"]), CBR)["cbr_okno"].iloc[0] == 0.0  # в день d оно уже не «впереди»


def test_mutaciya_zasedanie_bez_known_from():
    p = panel(["2019-12-20"], ["2020-04-15"])  # календарь 2020 ещё не известен (known_from = 01.01.2020)
    assert KL.zasedaniya(p, CBR)["cbr_okno"].iloc[0] == 0.0
    mut = KL.zasedaniya(p, CBR, bez_known_from=True)
    assert mut["cbr_okno"].iloc[0] == 1.0 and mut["cbr_dni_do"].iloc[0] == 91.0  # мутант «видит» 20.03 и внеплановое 10.04


def test_zasedaniya_ne_zavisyat_ot_zapisej_izvestnyh_pozzhe_d():
    p = panel(["2020-03-01", "2020-04-02"], ["2020-03-20", "2020-04-20"])
    a = KL.zasedaniya(p, CBR)
    b = KL.zasedaniya(p, CBR[CBR["known_from"] <= T("2020-04-02")])
    assert a.equals(b)


def test_kalendar_dni_nedeli_i_vyhodnye():
    cal = pd.DataFrame({"date": pd.to_datetime(["2025-03-01", "2025-03-03"]), "vyh": [1, 0]})
    r = KL.kalendar(panel(["2025-03-01", "2019-03-02"], ["2025-03-03", "2019-03-04"]), cal)
    assert r["dow_d"].tolist() == [5.0, 5.0] and r["dow_tp"].tolist() == [0.0, 0.0]
    assert r["vyh_d"].tolist() == [1, 0] and r["kal_d"].tolist() == [1, 0]  # 2019: календаря нет — флаг 0 выведен, kal = 0
    assert r["vyh_tp"].tolist() == [0, 0] and r["kal_tp"].tolist() == [1, 0]
