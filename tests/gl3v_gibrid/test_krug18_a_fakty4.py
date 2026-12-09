"""Круг 18, часть А (Z36, К21): сведение четырёх проходов и три уточнения (`div_fakty4`). Известные ответы: У-25 (HYDR 2019: 0,0367388 против 0,0367 — совпало), У-26 (время LKOH пусто — публикация известна со следующего дня), нечисловой размер рекомендации не используется,
четвёртый проход заменяет подтверждённую строку раннего; на настоящих файлах — первые три прохода без уточнений побитно равны `div_fakty3.zagruzit3`, события четырёх проходов.
Мутации: (а) У-26 не применено; (б) У-25 сравнивает без округления; (в) нечисловой размер приводится к числу; (г) четвёртый проход не заменяет подтверждённую строку раннего — каждая ловится."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_dop as DD, div_fakty as DF, div_fakty3 as D3, div_fakty4 as D4

T = pd.Timestamp
CAL = pd.bdate_range("2019-12-01", "2020-12-31").to_numpy("datetime64[ns]")
RAW = pd.DataFrame(dict(ticker=["LKOH", "HYDR", "PHOR"], record_date=pd.to_datetime(["2020-07-10", "2020-07-09", "2020-07-14"]), dps=[350.0, 0.0367, 294.0],
                        announce_pit=pd.to_datetime(["2020-05-18", "2020-05-28", "2020-05-27"])))


def strok(t, rec, dps, rek_publ, rek_vr, rek_dps, sobr_publ, sobr_vr, sobr_dps, podtv=1, **kw):
    """Строка файла фактов: рекомендация и решение собрания подтверждены, реестр = дате реестра свода."""
    d = dict.fromkeys(DF.KOLONKI, np.nan) | dict(ticker=t, record_date_svod=rec, dps_svod=dps, rek_publ_data=rek_publ, rek_publ_vremya=rek_vr, rek_dps=rek_dps, rek_reestr=rec, rek_ist1="u", rek_podtv=podtv, sobr_data=sobr_publ,
                                                  sobr_publ_data=sobr_publ, sobr_publ_vremya=sobr_vr, sobr_dps=sobr_dps, sobr_reestr=rec, sobr_ist1="u", sobr_podtv=podtv)
    return d | kw


def papki(tmp_path, *prohody):
    """Папки проходов: каждая — один `PAKET_X.csv` из строк `prohody[i]`."""
    out = []
    for i, rows in enumerate(prohody):
        p = tmp_path / f"p{i}"
        p.mkdir()
        pd.DataFrame(rows, columns=DF.KOLONKI).to_csv(p / "PAKET_X.csv", index=False)
        out.append(p)
    return tuple(out)


LKOH = strok("LKOH", "2020-07-10", 350.0, "2020-05-18", "16:02", 350.0, "2020-06-23", "12:00", 350.0)
HYDR = strok("HYDR", "2020-07-09", 0.0367, "2020-05-28", "15:32", 0.0367388, "2020-07-01", "13:19", 0.0367388)
PHOR = strok("PHOR", "2020-07-14", 294.0, "2020-05-27", "19:55", "165/234/309", "2020-07-03", "20:39", 294.0)


def zagruzit(tmp_path, u, rows=((LKOH, HYDR), (PHOR,))):
    return D4.zagruzit4(RAW, CAL, papki(tmp_path, *rows), u).set_index("ticker")


# ---- У-25 ---------------------------------------------------------------------------------------------------------------------------------------------
def proverit_u25(tmp_path):
    """Известный ответ: размер источника 0,0367388 при своде 0,0367 совпал после округления до 4 знаков (относительное расхождение 1,06e-3 > 1e-3) — решение собрания используется, рекомендация «утверждена»; без У-25 — нет."""
    da = zagruzit(tmp_path / "a", D4.Utochneniya(True, True, True))
    assert bool(da.loc["HYDR", "sobr_ok"]) and bool(da.loc["HYDR", "rek_utv"]) and da.loc["HYDR", "sobr_izv"] == T("2020-07-01")
    net = zagruzit(tmp_path / "b", D4.Utochneniya(False, True, True))
    assert not bool(net.loc["HYDR", "sobr_ok"]) and not bool(net.loc["HYDR", "rek_utv"]) and "не совпали" in net.loc["HYDR", "prichina_sobr"]


def test_u25_razmer_posle_okrugleniya_sovpal_i_otnositelnyj_dopusk(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    proverit_u25(tmp_path)
    assert D4.znakov(0.0367) == 4 and D4.znakov(5.0) == 0 and D4.znakov(412.13) == 2 and D4.znakov(0.003454) == 6
    for svod, dps, ozhid in ((0.0367, 0.0367388, True), (0.0367, 0.0369, False), (0.06, 0.0600458012915, True), (5.45, 5.4465, True), (0.003454, 0.00345, False), (0.2837, 0.28365531801897, True), (498.0, 498.4, True), (498.0, 500.0, False)):
        assert D4.razmer_sovpal(svod, dps) is ozhid, (svod, dps)
    assert D4.sovpalo4(0.0367, 0.0367388, T("2020-07-09"), T("2020-07-09")) and not D4.sovpalo4(0.0367, 0.0367388, T("2020-07-09"), T("2020-07-10")) and not D4.sovpalo4(0.0367, np.nan, T("2020-07-09"), T("2020-07-09"))


def test_mutaciya_b_u25_bez_okrugleniya_lovitsya(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(D4, "razmer_sovpal", lambda svod, dps: bool(abs(dps - svod) <= D4.TOL * abs(svod)))  # только относительный допуск
        with pytest.raises(AssertionError):
            proverit_u25(tmp_path)


# ---- У-26 ---------------------------------------------------------------------------------------------------------------------------------------------
def proverit_u26(tmp_path):
    """Известный ответ: у LKOH время пусто — рекомендация (16:02) и решение (12:00) известны со следующего дня; у других тикеров время работает (HYDR: решение 13:19 известно в день публикации)."""
    da = zagruzit(tmp_path / "a", D4.Utochneniya(True, True, True))
    assert (da.loc["LKOH", "rek_izv"], da.loc["LKOH", "sobr_izv"]) == (T("2020-05-19"), T("2020-06-24")) and da.loc["HYDR", "sobr_izv"] == T("2020-07-01")
    net = zagruzit(tmp_path / "b", D4.Utochneniya(True, False, True))
    assert (net.loc["LKOH", "rek_izv"], net.loc["LKOH", "sobr_izv"]) == (T("2020-05-18"), T("2020-06-23"))


def test_u26_vremya_lkoh_pusto_publikaciya_so_sleduyushchego_dnya(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    proverit_u26(tmp_path)
    F = pd.DataFrame(dict(ticker=["LKOH", "SBER"], rek_publ_vremya=["14:02", "14:02"], sobr_publ_vremya=["16:16", "16:16"], rek_dps=[1.0, 2.0]))
    G = D4.ubrat_vremya_lkoh(F)
    assert G["rek_publ_vremya"].isna().tolist() == [True, False] and G["sobr_publ_vremya"].isna().tolist() == [True, False] and G["rek_dps"].tolist() == [1.0, 2.0] and F["rek_publ_vremya"].notna().all()


def test_mutaciya_a_u26_ne_primeneno_lovitsya(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(D4, "ubrat_vremya_lkoh", lambda F: F)  # LKOH с временем считается известным в день публикации
        with pytest.raises(AssertionError):
            proverit_u26(tmp_path)


# ---- нечисловой размер --------------------------------------------------------------------------------------------------------------------------------
def proverit_nechisl(tmp_path):
    """Известный ответ: рекомендация с размером «165/234/309» не используется (причина — нечисловой размер), решение собрания того же события — используется; выключено — остановка `ValueError`."""
    da = zagruzit(tmp_path / "a", D4.VSE)
    assert not bool(da.loc["PHOR", "rek_ok"]) and "нечисловой размер" in da.loc["PHOR", "prichina_rek"] and da.loc["PHOR", "rek_dps_tekst"] == "165/234/309" and bool(da.loc["PHOR", "sobr_ok"])
    with pytest.raises(ValueError, match="нечисловой"):
        zagruzit(tmp_path / "b", D4.Utochneniya(True, True, False))


def test_nechislovoj_razmer_rekomendacii_ne_ispolzuetsya(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    proverit_nechisl(tmp_path)
    assert np.isnan(D4.chislo("не менее 5")) and np.isnan(D4.chislo("165/234/309")) and D4.chislo("5,25") == 5.25 and D4.chislo("0.0466245") == 0.0466245


def test_mutaciya_v_nechislovoj_razmer_privoditsya_k_chislu_lovitsya(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(D4, "chislo", lambda t: float(re.search(r"[\d.]+", str(t)).group()))  # первое число из текста
        with pytest.raises(AssertionError):
            proverit_nechisl(tmp_path)


# ---- четвёртый проход ---------------------------------------------------------------------------------------------------------------------------------
def sobr(publ, vremya, dps=5.0, podtv=1):
    return dict(ticker="AAAA", record_date_svod="2020-02-03", dps_svod=5.0, sobr_data=publ, sobr_publ_data=publ, sobr_publ_vremya=vremya, sobr_dps=dps, sobr_reestr="2020-02-03", sobr_ist1="u", sobr_podtv=podtv)


def frame(paket, *rows):
    d = pd.DataFrame([dict.fromkeys(DF.KOLONKI, np.nan) | r for r in rows], columns=DF.KOLONKI)
    for c in DF.DATY:
        d[c] = pd.to_datetime(d[c])
    for c in ("dps_svod", "rek_dps", "sobr_dps"):
        d[c] = d[c].astype(float)
    return d.assign(paket=paket, rek_podtv=d["rek_podtv"].fillna(0).astype(int), sobr_podtv=d["sobr_podtv"].fillna(0).astype(int))


def proverit_chetvertyj():
    """Известный ответ: четвёртый проход заменяет подтверждённую строку первого — при равных датах (его время и размер), при более поздней дате; при более ранней дате остаётся строка с поздней; неподтверждённая строка четвёртого не заменяет."""
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-15", "10:00")), frame("B"), frame("C"), frame("D", sobr("2020-01-15", "17:00", dps=5.0004))])
    assert (F["sobr_publ_vremya"].iloc[0], F["sobr_dps"].iloc[0], i["sobr_prohod"].iloc[0], i["sobr_podtv_prohody"].iloc[0]) == ("17:00", 5.0004, 4, "1,4")
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-15", "10:00")), frame("B"), frame("C"), frame("D", sobr("2020-01-20", "09:00"))])
    assert (F["sobr_publ_data"].iloc[0], i["sobr_prohod"].iloc[0]) == (T("2020-01-20"), 4)
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-15", "10:00")), frame("B"), frame("C"), frame("D", sobr("2020-01-10", "09:00"))])
    assert (F["sobr_publ_data"].iloc[0], i["sobr_prohod"].iloc[0]) == (T("2020-01-15"), 1)
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-15", "10:00")), frame("B"), frame("C"), frame("D", sobr("2020-01-20", "09:00", podtv=0))])
    assert (F["sobr_publ_data"].iloc[0], i["sobr_prohod"].iloc[0]) == (T("2020-01-15"), 1)


def test_chetvertyj_prohod_zamenyaet_podtverzhdennuyu_stroku_rannego():
    proverit_chetvertyj()


def test_mutaciya_g_chetvertyj_prohod_ne_zamenyaet_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(D3, "vybrat", lambda staraya, novaya, ds, dn: staraya)  # поздний проход ничего не заменяет
        with pytest.raises(AssertionError):
            proverit_chetvertyj()


# ---- настоящие файлы ----------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ktx():
    return DD.kontekst()


def sobytie(S, t, d, dps=None):
    q = S[(S["ticker"] == t) & (S["record_date"] == T(d)) & ((S["dps_svod"] == dps) if dps is not None else True)]
    assert len(q) == 1
    return q.iloc[0]


def test_tri_prohoda_bez_utochnenij_pobitovo_ravny_zagruzit3(ktx):
    a = D3.zagruzit3(ktx["raw"], ktx["cal"])
    b = D4.zagruzit4(ktx["raw"], ktx["cal"], D4.PAPKI4[:3], D4.NET)
    pd.testing.assert_frame_equal(a[DF.STOLBCY].reset_index(drop=True), b[DF.STOLBCY].reset_index(drop=True), check_dtype=False)


def test_chetyre_prohoda_sobytiya_i_utochneniya_na_nastoyashchih_faktah(ktx):
    S = D4.zagruzit4(ktx["raw"], ktx["cal"])
    assert len(S) == 129 and S["v_nabore"].all() and int(S["sobr_ok"].sum()) == 79 and int(S["rek_ok"].sum()) == 64 and (S["rashozhdenie_rek"].fillna("") == "").all() and (S["rashozhdenie_sobr"].fillna("") == "").all()
    h = sobytie(S, "HYDR", "2019-07-09")  # У-25: размер 0,0367388 против 0,0367 в своде
    assert bool(h["sobr_ok"]) and h["sobr_izv"] == T("2019-07-03") and bool(h["rek_utv"])
    l = sobytie(S, "LKOH", "2024-05-07")  # У-26: решение 26.04.2024 «16:16», рекомендация 22.03.2024 «14:02» — время пусто, известно со следующего дня
    assert (l["sobr_izv"], l["rek_izv"], l["sobr_vremya"]) == (T("2024-04-27"), T("2024-03-23"), "")
    for d in (294.0, 15.0):  # нечисловой размер «165/234/309»: рекомендация не используется, решение — да
        p = sobytie(S, "PHOR", "2024-07-11", d)
        assert not bool(p["rek_ok"]) and bool(p["sobr_ok"]) and "нечисловой размер" in p["prichina_rek"] and p["rek_dps_tekst"] == "165/234/309" and p["prohody"] == "4"
    assert not bool(sobytie(S, "TATN", "2023-01-10")["sobr_ok"])  # У-23 действует
    s3, s4 = (D4.zagruzit4(ktx["raw"], ktx["cal"], D4.PAPKI4[:3], D4.Utochneniya(True, True, n)) for n in (False, True))  # нечисловых значений в трёх проходах нет — ступень 4 равна ступени 3
    pd.testing.assert_frame_equal(s3[D4.STOLBCY4].reset_index(drop=True), s4[D4.STOLBCY4].reset_index(drop=True), check_dtype=False)


def test_mutacii_a_b_v_na_nastoyashchih_faktah(ktx, monkeypatch):
    def snimok(u):
        S = D4.zagruzit4(ktx["raw"], ktx["cal"], D4.PAPKI4[:4], u)
        return sobytie(S, "LKOH", "2024-05-07")["sobr_izv"], bool(sobytie(S, "HYDR", "2019-07-09")["sobr_ok"]), bool(sobytie(S, "PHOR", "2024-07-11", 294.0)["rek_ok"])
    assert snimok(D4.VSE) == (T("2024-04-27"), True, False)
    with monkeypatch.context() as mp:
        mp.setattr(D4, "ubrat_vremya_lkoh", lambda F: F)
        mp.setattr(D4, "razmer_sovpal", lambda svod, dps: bool(abs(dps - svod) <= D4.TOL * abs(svod)))
        mp.setattr(D4, "chislo", lambda t: float(re.search(r"[\d.]+", str(t)).group()))
        assert snimok(D4.VSE) == (T("2024-04-26"), False, True)  # все три мутации меняют ответ на настоящих фактах
