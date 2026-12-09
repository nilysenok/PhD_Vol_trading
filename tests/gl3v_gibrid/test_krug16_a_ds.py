"""Круг 16, часть А (Z29, К19): слой Дс — дата решения собрания вместо max(announce_pit, реестр − 10 дней). Известный ответ на синтетике: событие AAA, реестр вторник 12.05.2020, T+2 → день гэпа понедельник 11.05.2020, размер 30 при цене 1000 → g² = ln(0,97)²;
прежняя дата известности 02.05 (суббота) → первая строка прежнего правила 04.05; Дс — со следующего дня после публикации (K < d) или в день публикации со временем ≤ 18:00; применяется в обе стороны; без фактов — побитно прежние столбцы; контроль — гэп событий Дс на сессию позже;
мутация (е) — при публикации позже прежней даты событие остаётся известным по прежней."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import div_dop as DD, div_fakty as DF, pravila_ds as DS

T = pd.Timestamp
CAL = pd.bdate_range("2020-01-01", "2020-12-31").to_numpy("datetime64[ns]")
CLOSE = pd.DataFrame([dict(ticker="AAA", date=pd.Timestamp(d), close=1000.0) for d in CAL])
RAW = pd.DataFrame(dict(ticker=["AAA"], record_date=[T("2020-05-12")], dps=[30.0], announce_pit=[T("2020-03-26")]))
G2 = float(np.log1p(-30.0 / 1000.0) ** 2)
GAP = T("2020-05-11")
DATY = [T(d) for d in pd.bdate_range("2020-04-27", "2020-05-08")]


def lenta():
    """Строки одной бумаги: дата 27.04–08.05, цель — день гэпа (11.05), и те же даты с целью 12.05 (для контроля)."""
    return pd.DataFrame([dict(ticker="AAA", date=d, tp=tp) for tp in (GAP, T("2020-05-12")) for d in DATY])


def fakt(**kw):
    return dict.fromkeys(DF.KOLONKI, np.nan) | dict(ticker="AAA", record_date_svod=T("2020-05-12"), dps_svod=30.0, rek_podtv=0, sobr_podtv=1, paket="P", sobr_dps=30.0, sobr_reestr=T("2020-05-12")) | kw


def S_s(**kw):
    return DF.svesti(pd.DataFrame([fakt(**kw)]), RAW, CAL)


def flagi(S, sdvig=False, tp=GAP):
    df = lenta()
    k = DS.zamenit_ds(df, RAW, CAL, CLOSE, S, sdvig)
    m = (df["tp"] == tp).to_numpy()
    return {d: (int(g), round(float(q), 12)) for d, g, q in zip(df["date"][m], k["div_s_gap_tp"][m], k["div_s_g2"][m])}


def pervaya_data(f):
    return min(d for d, (g, _) in f.items() if g == 1)


def test_prezhnee_pravilo_pervaya_stroka_04_05():
    k = DD.zamenit(lenta(), RAW, CAL, CLOSE)
    m = (lenta()["tp"] == GAP).to_numpy()
    d = lenta()["date"][m]
    assert d[k["div_s_gap_tp"].to_numpy()[m] == 1].min() == T("2020-05-04")  # 02.05 — суббота
    np.testing.assert_allclose(k["div_s_g2"].to_numpy()[m][d == T("2020-05-04")], G2)


def test_ds_ranshe_publikaciya_v_den_sobraniya_bez_vremeni_izvestna_s_sleduyushchego_dnya():
    f = flagi(S_s(sobr_publ_data=T("2020-04-29")))
    assert pervaya_data(f) == T("2020-04-30") and f[T("2020-04-29")] == (0, f[T("2020-04-29")][1]) and f[T("2020-04-30")] == (1, round(G2, 12))
    assert all(g == 1 for d, (g, _) in f.items() if d >= T("2020-04-30"))


def test_ds_vremya_do_18_izvestno_v_den_publikacii_posle_18_net():
    assert pervaya_data(flagi(S_s(sobr_publ_data=T("2020-04-29"), sobr_publ_vremya="14:38"))) == T("2020-04-29")
    assert pervaya_data(flagi(S_s(sobr_publ_data=T("2020-04-29"), sobr_publ_vremya="18:29"))) == T("2020-04-30")


def test_ds_v_obe_storony_publikaciya_pozzhe_prezhnej_daty_sobytie_izvestno_pozzhe():
    f = flagi(S_s(sobr_publ_data=T("2020-05-06")))  # решение опубликовано 06.05 (позже прежней даты 02.05): известно с 07.05
    assert pervaya_data(f) == T("2020-05-07")
    assert [f[T(d)][0] for d in ("2020-05-04", "2020-05-05", "2020-05-06", "2020-05-07")] == [0, 0, 0, 1]  # по прежнему правилу 04.05 — 1: «в обе стороны»


def test_mutaciya_e_pri_pozdnej_publikacii_ostaetsya_izvestnym_po_prezhnej(monkeypatch):
    S = S_s(sobr_publ_data=T("2020-05-06"))
    assert pervaya_data(flagi(S)) == T("2020-05-07")
    with monkeypatch.context() as mp:
        mp.setattr(DS, "vybrat_izvestnost", lambda staraya, novaya: min(staraya, novaya))
        assert pervaya_data(flagi(S)) == T("2020-05-04")  # мутант: известный ответ (07.05) нарушен
        assert pervaya_data(flagi(S_s(sobr_publ_data=T("2020-04-29")))) == T("2020-04-30")  # ранняя дата мутантом не меняется: тест на «позже» нужен


def test_bez_faktov_i_s_nepodtverzhdennymi_stolbcy_pobitno_prezhnie():
    df = lenta()
    ref = DD.zamenit(df, RAW, CAL, CLOSE)
    for S in (DF.svesti(DF.chitat(DF.PAPKA / "net_takoj"), RAW, CAL), S_s(sobr_publ_data=T("2020-04-29"), sobr_podtv=0), S_s(sobr_publ_data=T("2020-04-29"), sobr_dps=31.0)):
        k = DS.zamenit_ds(df, RAW, CAL, CLOSE, S)
        assert k["div_s_gap_tp"].to_numpy().tobytes() == ref["div_s_gap_tp"].to_numpy().tobytes() and k["div_s_g2"].to_numpy().tobytes() == ref["div_s_g2"].to_numpy().tobytes()
    assert not (S_s(sobr_publ_data=T("2020-04-29"), sobr_dps=31.0)["sobr_ok"]).any()


def test_ds_menyaet_tolko_stolbcy_gap_tp_i_g2():
    df = lenta().assign(rv=1.0, vyh_d=0.0)
    k = DS.zamenit_ds(df, RAW, CAL, CLOSE, S_s(sobr_publ_data=T("2020-04-29")))
    assert (k[["ticker", "date", "tp", "rv", "vyh_d"]].to_numpy() == df[["ticker", "date", "tp", "rv", "vyh_d"]].to_numpy()).all()


def test_kontrol_gap_sobytij_ds_na_sessiyu_pozzhe():
    S = S_s(sobr_publ_data=T("2020-04-29"))
    nast, kon = flagi(S, tp=GAP), flagi(S, sdvig=True, tp=GAP)
    assert all(g == 0 for g, _ in kon.values())  # цель 11.05 — уже не день гэпа
    kon12 = flagi(S, sdvig=True, tp=T("2020-05-12"))
    assert pervaya_data(kon12) == T("2020-04-30") and pervaya_data(nast) == T("2020-04-30")  # слагаемое то же, на цели 12.05
    S0 = S_s(sobr_publ_data=T("2020-04-29"), sobr_dps=31.0)  # событие не использовано в Дс — не сдвигается
    assert all(g == 1 for d, (g, _) in flagi(S0, sdvig=True, tp=GAP).items() if d >= T("2020-05-04"))
