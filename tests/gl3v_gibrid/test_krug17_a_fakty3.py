"""Круг 17, часть А (Z33, К20): сведение трёх проходов фактов (`div_fakty3`). Известные ответы на синтетике: замена строки ранней строкой позднего прохода, при двух подтверждённых датах — более поздняя (и её время), неподтверждённая строка не заменяет,
исключение У-23 (TATN, реестр 2023-01-10), расхождение двух подтверждённых строк одного прохода — остановка; на настоящих файлах: первый проход побитно равен `div_fakty.zagruzit` (круг 16), известные события трёх проходов.
Мутации: (а) при двух подтверждённых датах берётся ранняя — ловится; (б) исключение У-23 не применено — ловится."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_dop as DD, div_fakty as DF, div_fakty3 as D3

T = pd.Timestamp


def frame(paket: str, *rows: dict) -> pd.DataFrame:
    """Таблица прохода в формате `div_fakty.chitat` (даты — Timestamp, размеры — float, `*_podtv` — 0/1, столбец `paket`)."""
    d = pd.DataFrame([dict.fromkeys(DF.KOLONKI, np.nan) | r for r in rows], columns=DF.KOLONKI)
    for c in DF.DATY:
        d[c] = pd.to_datetime(d[c])
    for c in ("dps_svod", "rek_dps", "sobr_dps"):
        d[c] = d[c].astype(float)
    return d.assign(paket=paket, rek_podtv=d["rek_podtv"].fillna(0).astype(int), sobr_podtv=d["sobr_podtv"].fillna(0).astype(int))


def sobr(publ, vremya=np.nan, podtv=1, dps=5.0, reestr="2020-02-01", **kw):
    return dict(ticker="AAAA", record_date_svod="2020-02-01", dps_svod=5.0, sobr_data=publ, sobr_publ_data=publ, sobr_publ_vremya=vremya, sobr_dps=dps, sobr_reestr=reestr, sobr_ist1="u1", sobr_podtv=podtv) | kw


def sobr_u23(**kw):
    return dict(ticker="TATN", record_date_svod="2023-01-10", dps_svod=6.86, sobr_data="2022-12-27", sobr_publ_data="2022-12-27", sobr_publ_vremya="15:21", sobr_dps=6.86, sobr_reestr="2023-01-10", sobr_ist1="u", sobr_podtv=1,
                rek_publ_data="2022-11-16", rek_dps=6.86, rek_reestr="2023-01-10", rek_ist1="u", rek_podtv=1) | kw


def odna(F: pd.DataFrame, info: pd.DataFrame, i: int = 0):
    return F.iloc[i], info.iloc[i]


# ---- замена и более поздняя дата ----------------------------------------------------------------------------------------------------------------------
def proverit_pozdnyuyu():
    """Известный ответ: подтверждены обе строки, даты публикации различны — берётся строка с более поздней датой (дата, время, размер), где бы она ни стояла."""
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-20", "10:00", dps=5.0)), frame("B", sobr("2020-01-10", "11:00", dps=5.0004))])
    r, f = odna(F, i)
    assert (r["sobr_publ_data"], r["sobr_publ_vremya"], r["sobr_dps"], f["sobr_prohod"]) == (T("2020-01-20"), "10:00", 5.0, 1)  # поздняя дата — в раннем проходе
    assert "проходы 1 и 2" in f["rashozhdenie_sobr"] and "взят проход 1" in f["rashozhdenie_sobr"] and f["sobr_podtv_prohody"] == "1,2"
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-10", "10:00")), frame("B", sobr("2020-01-20", "11:00"))])
    r, f = odna(F, i)
    assert (r["sobr_publ_data"], r["sobr_publ_vremya"], f["sobr_prohod"]) == (T("2020-01-20"), "11:00", 2)


def test_dve_podtverzhdennye_daty_beretsya_pozdnyaya_i_ee_vremya():
    proverit_pozdnyuyu()


def test_mutaciya_a_pri_dvuh_podtverzhdennyh_datah_beretsya_rannyaya_lovitsya(monkeypatch):
    def rannyaya(staraya, novaya, ds, dn):
        return novaya if not (pd.notna(ds) and pd.notna(dn) and ds != dn) or dn < ds else staraya  # различны — более ранняя дата; равны — поздний проход
    with monkeypatch.context() as mp:
        mp.setattr(D3, "vybrat", rannyaya)
        with pytest.raises(AssertionError):
            proverit_pozdnyuyu()


def test_pozdnij_prohod_zamenyaet_pri_ravnyh_datah_i_neprovedennyj_ne_zamenyaet():
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-15", "10:00")), frame("B", sobr("2020-01-15", "17:00"))])
    r, f = odna(F, i)
    assert (r["sobr_publ_vremya"], f["sobr_prohod"], r["paket"], f["prohody"]) == ("17:00", 2, "A,B", "1,2")  # даты равны — заменяет поздний проход (его время)
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-15", "10:00")), frame("B", sobr("2020-01-12", "09:00", podtv=0))])
    r, f = odna(F, i)
    assert (r["sobr_publ_data"], r["sobr_publ_vremya"], f["sobr_prohod"], f["rashozhdenie_sobr"]) == (T("2020-01-15"), "10:00", 1, "")  # неподтверждённая строка подтверждённую не заменяет


def test_podtverzhdenie_tolko_v_pozdnem_prohode_i_gruppy_svodyatsya_nezavisimo():
    rek = dict(ticker="AAAA", record_date_svod="2020-02-01", dps_svod=5.0, rek_publ_data="2019-12-01", rek_dps=5.0, rek_reestr="2020-02-01", rek_ist1="r", rek_podtv=1)
    F, i = D3.svesti_prohody([frame("A", rek | sobr("2020-01-15", "10:00", podtv=0)), frame("B", sobr("2020-01-16", "09:00"))])
    r, f = odna(F, i)
    assert (r["rek_podtv"], r["sobr_podtv"], f["rek_prohod"], f["sobr_prohod"]) == (1, 1, 1, 2)  # rek — из первого прохода, sobr — из второго
    assert r["sobr_publ_data"] == T("2020-01-16") and r["rek_publ_data"] == T("2019-12-01")


def test_dva_sobytiya_s_raznym_razmerom_ne_slivayutsya():
    F, i = D3.svesti_prohody([frame("A", sobr("2020-01-15", dps_svod=256.0, dps=256.0), sobr("2020-01-15", dps_svod=537.0, dps=537.0))])
    assert len(F) == 2 and sorted(F["dps_svod"]) == [256.0, 537.0]


# ---- исключение У-23 ----------------------------------------------------------------------------------------------------------------------------------
def proverit_u23():
    """Известный ответ: решение TATN с реестром 2023-01-10 не подтверждено, рекомендация остаётся; решение того же тикера с другим реестром и другой бумаги с тем же реестром — остаются."""
    drugoj = sobr_u23(record_date_svod="2024-01-09", sobr_reestr="2024-01-09", rek_reestr="2024-01-09")
    inoj = sobr_u23(ticker="LKOH")
    F, i = D3.svesti_prohody([frame("A", sobr_u23(sobr_podtv=0)), frame("B", sobr_u23(), drugoj, inoj)])
    g = F.set_index(["ticker", "record_date_svod"])
    f = i.set_index(["ticker", "record_date"])
    assert g.loc[("TATN", T("2023-01-10")), "sobr_podtv"] == 0 and g.loc[("TATN", T("2023-01-10")), "rek_podtv"] == 1 and bool(f.loc[("TATN", T("2023-01-10")), "u23"])
    assert g.loc[("TATN", T("2024-01-09")), "sobr_podtv"] == 1 and g.loc[("LKOH", T("2023-01-10")), "sobr_podtv"] == 1 and not f["u23"].drop(("TATN", T("2023-01-10"))).any()


def test_isklyuchenie_u23_resheniya_tatn_s_reestrom_2023_01_10():
    proverit_u23()


def test_mutaciya_b_isklyuchenie_u23_ne_primeneno_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(D3, "isklyuchit_u23", lambda F: F)
        with pytest.raises(AssertionError):
            proverit_u23()


def test_dve_podtverzhdennye_stroki_odnogo_prohoda_rashodyatsya_ostanovka():
    with pytest.raises(ValueError, match="расходятся"):
        D3.svesti_prohody([pd.concat([frame("A", sobr("2020-01-15", "10:00")), frame("B", sobr("2020-01-15", "10:00", dps=5.5))], ignore_index=True)])
    F, i = D3.svesti_prohody([pd.concat([frame("A", sobr("2020-01-15", "10:00")), frame("B", sobr("2020-01-15", "10:00"))], ignore_index=True)])  # одинаковые — не ошибка
    assert len(F) == 1 and F["paket"].iloc[0] == "A,B"


def test_pustoj_nabor_i_pustye_papki():
    F, i = D3.svesti_prohody([])
    assert len(F) == 0 and len(i) == 0 and list(F.columns) == [*DF.KOLONKI, "paket"]


# ---- настоящие файлы ----------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ktx():
    return DD.kontekst()


def test_pervyj_prohod_pobitovo_raven_krugu_16(ktx):
    a = DF.zagruzit(ktx["raw"], ktx["cal"], D3.PAPKI[0])
    b = D3.zagruzit3(ktx["raw"], ktx["cal"], D3.PAPKI[:1])
    pd.testing.assert_frame_equal(a[DF.STOLBCY].reset_index(drop=True), b[DF.STOLBCY].reset_index(drop=True), check_dtype=False)


def sobytie(S: pd.DataFrame, t: str, d: str):
    q = S[(S["ticker"] == t) & (S["record_date"] == T(d))]
    assert len(q) == 1
    return q.iloc[0]


def test_tri_prohoda_izvestnye_sobytiya(ktx):
    S = D3.zagruzit3(ktx["raw"], ktx["cal"])
    assert len(S) == 88 and S["v_nabore"].all()  # 88 событий в трёх проходах (LKOH 2022-12-21 — две выплаты), все в рабочем наборе
    u = sobytie(S, "TATN", "2023-01-10")
    assert not u["sobr_ok"] and bool(u["u23"]) and u["sobr_podtv"] == 0  # исключение У-23: решение собрания не используется
    p = sobytie(S, "PHOR", "2022-10-03")
    assert bool(p["sobr_ok"]) and p["sobr_izv"] == T("2022-09-24") and p["sobr_prohod"] == 2  # публикация 23.09.2022 в 18:07 — после 18:00, известно со следующего дня
    m = sobytie(S, "MTSS", "2020-01-10")
    assert bool(m["rek_ok"]) and bool(m["sobr_ok"]) and m["sobr_izv"] == T("2020-01-01") and m["rek_prohod"] == 2  # публикация решения 31.12.2019 без времени — со следующего дня
    g = sobytie(S, "TATN", "2019-07-05")
    assert g["prohody"] == "3" and bool(g["sobr_ok"]) and not bool(g["rek_ok"])  # третий проход: решение подтверждено, рекомендация без даты реестра не используется
    assert (S["rashozhdenie_rek"] == "").all() and (S["rashozhdenie_sobr"] == "").all()  # подтверждённые строки разных проходов не расходятся в данных
    assert int(S["sobr_ok"].sum()) == 51 and int(S["rek_ok"].sum()) == 43


def test_mutaciya_b_na_nastoyashchih_faktah_tatn_2023_stanovitsya_izvestnym(ktx, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(D3, "isklyuchit_u23", lambda F: F)
        S = D3.zagruzit3(ktx["raw"], ktx["cal"])
    assert bool(sobytie(S, "TATN", "2023-01-10")["sobr_ok"])  # без исключения решение TATN 2023 попало бы в Дс
