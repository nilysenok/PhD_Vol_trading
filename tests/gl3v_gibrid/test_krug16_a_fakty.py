"""Круг 16, часть А (Z29, К19): чтение и сведение фактов (`div_fakty`). Известные ответы на синтетике: известность публикации (K < d, K = d со временем ≤ 18:00 мск, без времени — нет), ключ события и размер (допуск 1e-3), единицы свода,
только `*_podtv = 1`, события в нескольких пакетах, пустая дата публикации решения собрания, любой набор файлов папки, расхождение двух подтверждённых строк — ошибка; мутации (а) K = d известно без времени, (д) используется событие с `*_podtv = 0`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_fakty as DF

T = pd.Timestamp
CAL = pd.bdate_range("2020-01-01", "2020-12-31").to_numpy("datetime64[ns]")
RAW = pd.DataFrame(dict(ticker=["AAA"], record_date=[T("2020-05-12")], dps=[30.0], announce_pit=[T("2020-03-26")]))


def fakt(paket="P1", **kw):
    """Строка факта по схеме Z27: событие AAA, реестр 12.05.2020, размер 30; поля `kw` перекрывают."""
    return dict.fromkeys(DF.KOLONKI, np.nan) | dict(ticker="AAA", record_date_svod=T("2020-05-12"), dps_svod=30.0, rek_podtv=0, sobr_podtv=0, paket=paket) | kw


def svedeno(*rows, raw=RAW):
    return DF.svesti(pd.DataFrame(list(rows)), raw, CAL)


def test_izvestno_s_K_men_d_K_ravno_d_so_vremenem_do_18_i_posle():
    k = T("2019-04-25")
    assert DF.izvestno_s(k, "12:31") == k  # K = d, время ≤ 18:00 — известно в день публикации
    assert DF.izvestno_s(k, "18:00") == k  # граница включена
    assert DF.izvestno_s(k, "18:01") == T("2019-04-26") and DF.izvestno_s(k, "18:29") == T("2019-04-26")
    assert DF.izvestno_s(k, np.nan) == T("2019-04-26") and DF.izvestno_s(k, "") == T("2019-04-26")  # без времени — только со следующего дня (K < d)
    assert pd.isna(DF.izvestno_s(pd.NaT, "10:00"))


def test_sobytie_s_podtverzhdennym_resheniem_data_i_prezhnyaya_data():
    S = svedeno(fakt(sobr_podtv=1, sobr_data=T("2020-04-29"), sobr_publ_data=T("2020-04-29"), sobr_dps=30.0, sobr_reestr=T("2020-05-12")))
    r = S.iloc[0]
    assert bool(r["sobr_ok"]) and r["sobr_izv"] == T("2020-04-30")  # публикация в день собрания без времени — известна с 30.04
    assert r["stary_izv"] == T("2020-05-02")  # max(announce_pit 26.03, реестр − 10 дней = 02.05)
    assert r["raw_i"] == 0 and bool(r["v_nabore"]) and not bool(r["rek_ok"])


def test_vremya_publikacii_uchityvaetsya():
    f = lambda v: svedeno(fakt(sobr_podtv=1, sobr_publ_data=T("2020-04-29"), sobr_publ_vremya=v, sobr_dps=30.0, sobr_reestr=T("2020-05-12"))).iloc[0]["sobr_izv"]  # noqa: E731
    assert f("14:38") == T("2020-04-29") and f("18:29") == T("2020-04-30") and f(np.nan) == T("2020-04-30")


def test_razmer_i_reestr_dolzhny_sovpast_so_svodom_inache_ne_ispolzuetsya():
    for kw in (dict(sobr_dps=31.0, sobr_reestr=T("2020-05-12")), dict(sobr_dps=30.0, sobr_reestr=T("2020-05-13")), dict(sobr_dps=np.nan, sobr_reestr=T("2020-05-12")), dict(sobr_dps=30.0, sobr_reestr=pd.NaT)):
        r = svedeno(fakt(sobr_podtv=1, sobr_publ_data=T("2020-04-29"), **kw)).iloc[0]
        assert not bool(r["sobr_ok"]) and "не совпали" in r["prichina_sobr"]
    ok = svedeno(fakt(sobr_podtv=1, sobr_publ_data=T("2020-04-29"), sobr_dps=30.0 * 1.0009, sobr_reestr=T("2020-05-12"))).iloc[0]  # относительный допуск 1e-3
    assert bool(ok["sobr_ok"])


def test_pustaya_data_publikacii_resheniya_sleduyushchij_torgovyj_den_posle_sobraniya():
    r = svedeno(fakt(sobr_podtv=1, sobr_data=T("2020-04-24"), sobr_dps=30.0, sobr_reestr=T("2020-05-12"))).iloc[0]  # пятница → K = понедельник 27.04, времени нет → известно с 28.04
    assert bool(r["sobr_ok"]) and r["sobr_izv"] == T("2020-04-28")


def test_tolko_podtverzhdennye_fakty_podtv_nol_ne_ispolzuetsya():
    r = svedeno(fakt(sobr_podtv=0, sobr_publ_data=T("2020-04-29"), sobr_dps=30.0, sobr_reestr=T("2020-05-12"), rek_podtv=0, rek_publ_data=T("2020-03-27"), rek_dps=30.0, rek_reestr=T("2020-05-12"), sobr_ist1="x")).iloc[0]
    assert not bool(r["sobr_ok"]) and not bool(r["rek_ok"]) and not bool(r["sobr_podtv"])


def test_mutaciya_d_sobytie_s_podtv_nol_lovitsya(monkeypatch):
    rows = [fakt(sobr_podtv=0, sobr_publ_data=T("2020-04-29"), sobr_dps=30.0, sobr_reestr=T("2020-05-12"))]
    assert not bool(svedeno(*rows).iloc[0]["sobr_ok"])
    with monkeypatch.context() as mp:
        mp.setattr(DF, "podtverzhdeno", lambda z: True)
        assert bool(svedeno(*rows).iloc[0]["sobr_ok"])  # мутант использует событие без подтверждения: известный ответ выше падает


def test_mutaciya_a_K_ravno_d_bez_vremeni_lovitsya(monkeypatch):
    k = T("2020-04-29")
    assert DF.izvestno_s(k, np.nan) == T("2020-04-30")
    with monkeypatch.context() as mp:
        mp.setattr(DF, "izvestno_s", lambda data, vremya: pd.Timestamp(data))  # мутант: K = d известно и без времени
        assert DF.izvestno_s(k, np.nan) != T("2020-04-30")
        r = svedeno(fakt(sobr_podtv=1, sobr_publ_data=k, sobr_dps=30.0, sobr_reestr=T("2020-05-12"))).iloc[0]
        assert r["sobr_izv"] == k  # известно на 29.04: известный ответ (30.04) нарушен


def test_rekomendaciya_trebuet_razmer_reestr_i_utverzhdenie_po_svodu():
    r = svedeno(fakt(rek_podtv=1, rek_publ_data=T("2020-03-26"), rek_publ_vremya="19:00", rek_dps=30.0, rek_reestr=T("2020-05-12"))).iloc[0]
    assert bool(r["rek_ok"]) and r["rek_izv"] == T("2020-03-27") and bool(r["rek_utv"]) and r["rek_dps"] == 30.0
    r = svedeno(fakt(rek_podtv=1, rek_publ_data=T("2020-03-26"), rek_publ_vremya="10:00", rek_dps=28.0, rek_reestr=T("2020-05-12"))).iloc[0]
    assert bool(r["rek_ok"]) and r["rek_izv"] == T("2020-03-26") and not bool(r["rek_utv"]) and r["rek_dps"] == 28.0  # размер рекомендации ≠ свода — не утверждена, размер рекомендованный
    r = svedeno(fakt(rek_podtv=1, rek_publ_data=T("2020-03-26"), rek_dps=30.0, rek_reestr=T("2020-05-13"))).iloc[0]
    assert bool(r["rek_ok"]) and not bool(r["rek_utv"])  # другая дата реестра — не утверждена
    for kw in (dict(rek_dps=30.0), dict(rek_reestr=T("2020-05-12")), dict()):  # нет размера или реестра — не используется
        assert not bool(svedeno(fakt(rek_podtv=1, rek_publ_data=T("2020-03-26"), **kw)).iloc[0]["rek_ok"])


def test_sobytie_v_neskolkih_paketah_gruppy_iz_podtverzhdennyh_strok():
    a = fakt("A", rek_podtv=1, rek_publ_data=T("2020-03-26"), rek_dps=30.0, rek_reestr=T("2020-05-12"))
    b = fakt("B", sobr_podtv=1, sobr_publ_data=T("2020-04-29"), sobr_dps=30.0, sobr_reestr=T("2020-05-12"))
    c = fakt("C", rek_dps=99.0, sobr_dps=99.0)  # неподтверждённая строка, поля не берутся
    S = svedeno(a, b, c)
    assert len(S) == 1 and S.iloc[0]["paket"] == "A,B,C" and bool(S.iloc[0]["rek_ok"]) and bool(S.iloc[0]["sobr_ok"]) and S.iloc[0]["rek_dps"] == 30.0
    b2 = fakt("D", sobr_podtv=1, sobr_publ_data=T("2020-04-30"), sobr_dps=30.0, sobr_reestr=T("2020-05-12"))
    with pytest.raises(ValueError, match="расходятся"):  # две подтверждённые строки расходятся — остановиться и доложить
        svedeno(a, b, b2)
    assert len(svedeno(b, dict(b, paket="E"))) == 1  # одинаковые подтверждённые строки — не расхождение


def test_dve_vyplaty_odnogo_reestra_razlichayutsya_po_razmeru():
    raw = pd.DataFrame(dict(ticker=["AAA", "AAA"], record_date=[T("2020-05-12")] * 2, dps=[30.0, 80.0], announce_pit=[T("2020-03-26"), T("2020-03-20")]))
    S = svedeno(fakt(dps_svod=80.0, rek_podtv=1, rek_publ_data=T("2020-03-20"), rek_dps=80.0, rek_reestr=T("2020-05-12")), fakt(dps_svod=30.0, rek_podtv=1, rek_publ_data=T("2020-03-26"), rek_dps=30.0, rek_reestr=T("2020-05-12")), raw=raw)
    assert sorted(S["raw_i"]) == [0, 1] and S.set_index("raw_i").loc[1, "rek_dps"] == 80.0


def test_sobytie_vne_nabora_ne_ispolzuetsya():
    r = svedeno(fakt(record_date_svod=T("2020-06-12"), sobr_podtv=1, sobr_publ_data=T("2020-04-29"), sobr_dps=30.0, sobr_reestr=T("2020-06-12"))).iloc[0]
    assert r["raw_i"] == -1 and not bool(r["v_nabore"]) and not bool(r["sobr_ok"]) and "нет в рабочем наборе" in r["prichina_sobr"]


def test_edinicy_svoda_privodyatsya_k_edinicam_cen():
    """VTBR до консолидации 5000:1 (15.07.2024): размер свода × 5000 — в единицах цен; ключ сверяется в единицах свода."""
    raw = pd.DataFrame(dict(ticker=["VTBR"], record_date=[T("2017-05-10")], dps=[5.85], announce_pit=[T("2017-03-23")]))
    r = svedeno(fakt(ticker="VTBR", record_date_svod=T("2017-05-10"), dps_svod=0.00117, rek_podtv=1, rek_publ_data=T("2017-03-27"), rek_dps=0.00117, rek_reestr=T("2017-05-10")), raw=raw).iloc[0]
    assert bool(r["rek_ok"]) and r["rek_dps"] == pytest.approx(5.85) and bool(r["rek_utv"])


def test_lyuboj_nabor_faylov_papki_prinimaetsya(tmp_path):
    cols = ",".join(DF.KOLONKI)
    (tmp_path / "PAKET_Z1.csv").write_text(cols + "\nAAA,2020-05-12,30.0,2020-03-26,10:00,30.0,2020-05-12,u1,,1,2020-04-29,2020-04-29,,30.0,2020-05-12,u2,,1,,,прим\n", encoding="utf-8")
    (tmp_path / "PAKET_Z2.csv").write_text(cols + "\nAAA,2020-05-12,30.0,,,,,,,0,,,,,,,,0,,,\n", encoding="utf-8")
    F = DF.chitat(tmp_path)
    assert len(F) == 2 and set(F["paket"]) == {"Z1", "Z2"} and F["sobr_podtv"].tolist() == [1, 0]
    S = DF.svesti(F, RAW, CAL)
    assert len(S) == 1 and bool(S.iloc[0]["rek_ok"]) and bool(S.iloc[0]["sobr_ok"])
    assert len(DF.chitat(tmp_path / "net")) == 0 and len(DF.svesti(DF.chitat(tmp_path / "net"), RAW, CAL)) == 0  # пустая папка — пустой набор
    (tmp_path / "PAKET_BAD.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="столбцы"):
        DF.chitat(tmp_path)


def test_nastoyashchie_fakty_proekta_chitayutsya():
    F = DF.chitat()
    assert len(F) >= 55 and {"A1", "A2", "B1", "B2"} <= set(F["paket"])  # на 09.12.2026: четыре пакета, 55 строк
    assert F["rek_podtv"].isin([0, 1]).all() and F["sobr_podtv"].isin([0, 1]).all()
