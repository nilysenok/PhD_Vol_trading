"""Круг 16, часть А (Z29, К19): слой Др — слагаемое p̂·c·g² по подтверждённой рекомендации, пока решение собрания не известно. Известный ответ на синтетике: событие AAA (рекомендация 30 на акцию известна с 27.03.2020, реестр вторник 12.05 → день гэпа 11.05, цена 1000),
решение известно с 02.05: g² = ln(0,97)², p̂ = (a + 1)/(n + 2) по исходам, известным на d; c — коэффициент ДК h5 по месяцу; две выплаты одного дня гэпа — сумма, каждая со своей даты; контроль — слагаемое на сессию позже;
мутации (б) размер и реестр свода вместо рекомендованных, (в) в p̂ входят неизвестные на d исходы, (г) слагаемое остаётся после известности решения (двойной счёт с D1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_fakty as DF, pravila_dr as DR

T = pd.Timestamp
CAL = pd.bdate_range("2020-01-01", "2020-12-31").to_numpy("datetime64[ns]")
CLOSE = pd.DataFrame([dict(ticker=t, date=pd.Timestamp(d), close=1000.0) for t in ("AAA", "BBB") for d in CAL])
GAP = T("2020-05-11")
G2_30 = float(np.log1p(-30.0 / 1000.0) ** 2)
G2_80 = float(np.log1p(-80.0 / 1000.0) ** 2)
DATY = [T(d) for d in ("2020-03-26", "2020-03-27", "2020-04-01", "2020-04-13", "2020-05-01", "2020-05-04", "2020-05-08")]


def sobytie(ticker="AAA", R="2020-03-27", X="2020-05-02", dps=30.0, utv=True, gap=GAP):
    return dict(ticker=ticker, record_date=T("2020-05-12"), gap=gap, R=T(R), X=T(X), dps=dps, utv=utv)


def E(*rows):
    return pd.DataFrame(list(rows), columns=DR.STOLBCY_E)


def lenta(tp=GAP, ticker="AAA"):
    return pd.DataFrame([dict(ticker=ticker, date=d, tp=tp) for d in DATY])


def term(e, c=1.0, df=None):
    df = lenta() if df is None else df
    return DR.slagaemoe(df, e, CLOSE, np.full(len(df), c))


def test_slagaemoe_izvestnyj_otvet_okno_rekomendacii():
    r = term(E(sobytie()), c=0.8)
    i = {d: k for k, d in enumerate(DATY)}
    assert r["term"][i[T("2020-03-26")]] == 0.0  # рекомендация ещё не известна (известна с 27.03)
    for d in ("2020-03-27", "2020-04-01", "2020-04-13", "2020-05-01"):
        assert r["term"][i[T(d)]] == pytest.approx(0.5 * 0.8 * G2_30, rel=1e-12) and r["phat"][i[T(d)]] == 0.5 and r["g2"][i[T(d)]] == pytest.approx(G2_30)  # n = 0 → p̂ = 1/2
    assert r["term"][i[T("2020-05-04")]] == 0.0 and r["term"][i[T("2020-05-08")]] == 0.0  # решение известно с 02.05: слагаемого нет (дальше действует D1)


def test_slagaemoe_tolko_na_stroke_s_celyu_den_gepa_i_svoej_bumagi():
    assert term(E(sobytie()), df=lenta(tp=T("2020-05-12")))["term"].max() == 0.0
    assert term(E(sobytie()), df=lenta(tp=T("2020-05-08")))["term"].max() == 0.0
    assert term(E(sobytie()), df=lenta(ticker="BBB"))["term"].max() == 0.0


def test_dve_vyplaty_odnogo_dnya_gepa_summa_kazhdaya_so_svoej_daty():
    r = term(E(sobytie(dps=30.0, R="2020-03-27"), sobytie(dps=50.0, R="2020-04-10")))
    i = {d: k for k, d in enumerate(DATY)}
    assert r["term"][i[T("2020-04-01")]] == pytest.approx(0.5 * G2_30) and r["n_ev"][i[T("2020-04-01")]] == 1  # вторая выплата ещё не известна
    assert r["term"][i[T("2020-04-13")]] == pytest.approx(0.5 * G2_80) and r["n_ev"][i[T("2020-04-13")]] == 2


def test_phat_po_izvestnym_iskhodam():
    e = E(sobytie("BBB", R="2020-01-10", X="2020-03-01", utv=True), sobytie("BBB", R="2020-01-20", X="2020-03-15", utv=False), sobytie("BBB", R="2020-02-10", X="2020-03-20", utv=True), sobytie())
    p, n, a = DR.phat(e, [T("2020-02-28"), T("2020-03-01"), T("2020-03-14"), T("2020-03-15"), T("2020-03-20")])
    np.testing.assert_allclose(n, [0, 1, 1, 2, 3])  # исход известен с даты решения (X ≤ d)
    np.testing.assert_allclose(a, [0, 1, 1, 1, 2])
    np.testing.assert_allclose(p, [1 / 2, 2 / 3, 2 / 3, 2 / 4, 3 / 5])  # (a + 1)/(n + 2)
    r = term(E(*e.to_dict("records")), df=lenta(), c=1.0)  # у AAA: событие 12.05, исходы BBB — все известны к 01.04: n = 3, a = 2
    assert r["phat"][2] == pytest.approx(3 / 5) and r["term"][2] == pytest.approx(3 / 5 * G2_30)


def test_koefficient_c_po_mesyacam_h5_i_rezhim_po_umolchaniyu():
    d = pd.to_datetime(["2020-03-02", "2020-03-31", "2020-04-01", "2020-04-30"])
    t = DR.c_po_mesyacam(d, [0.7, 0.7, 0.9, 0.9])
    assert DR.c_stroki(pd.to_datetime(["2020-03-15", "2020-04-20", "2020-06-01"]), t).tolist() == [0.7, 0.9, 1.0]  # месяца нет — c = 1
    with pytest.raises(ValueError, match="внутри месяца"):
        DR.c_po_mesyacam(d, [0.7, 0.8, 0.9, 0.9])


def test_kontrol_sloy_na_sessiyu_posle_dnya_gepa():
    e = E(sobytie())
    k = DR.sdvinut(e, CAL)
    assert k["gap"].iloc[0] == T("2020-05-12")
    assert term(k, df=lenta(tp=T("2020-05-12")))["term"][2] == pytest.approx(0.5 * G2_30) and term(k)["term"].max() == 0.0


def fakty(**rek):
    """Факт: рекомендация 28 (свод 30), реестр рекомендации среда 13.05 (свод 12.05)."""
    r = dict.fromkeys(DF.KOLONKI, np.nan) | dict(ticker="AAA", record_date_svod=T("2020-05-12"), dps_svod=30.0, rek_podtv=1, sobr_podtv=0, paket="P", rek_publ_data=T("2020-03-26"), rek_publ_vremya="10:00", rek_dps=28.0, rek_reestr=T("2020-05-13")) | rek
    raw = pd.DataFrame(dict(ticker=["AAA"], record_date=[T("2020-05-12")], dps=[30.0], announce_pit=[T("2020-03-26")]))
    return DF.svesti(pd.DataFrame([r]), raw, CAL), np.array([np.datetime64("2020-05-02")])


def test_sobytiya_dr_beret_rekomendovannye_razmer_i_reestr():
    S, X = fakty()
    e = DR.sobytiya_dr(S, X, CAL).iloc[0]
    assert e["dps"] == 28.0 and e["gap"] == T("2020-05-12") and e["R"] == T("2020-03-26") and not e["utv"]  # реестр 13.05 → гэп 12.05 (не 11.05); размер 28 (не 30)
    assert len(DR.sobytiya_dr(fakty(rek_reestr=np.nan)[0], X, CAL)) == 0  # без предложенной даты реестра — не используется


def test_mutaciya_b_razmer_i_reestr_svoda_lovitsya(monkeypatch):
    S, X = fakty()
    ok = DR.sobytiya_dr(S, X, CAL).iloc[0]
    with monkeypatch.context() as mp:
        mp.setattr(DR, "razmer_i_reestr", lambda r: (r.dps, r.record_date))  # мутант: утверждённый размер и реестр свода
        bad = DR.sobytiya_dr(S, X, CAL).iloc[0]
    assert (ok["dps"], ok["gap"]) == (28.0, T("2020-05-12")) and (bad["dps"], bad["gap"]) == (30.0, GAP)


def test_mutaciya_v_neizvestnye_iskhody_v_phat_lovitsya(monkeypatch):
    e = E(sobytie("BBB", R="2020-01-10", X="2020-04-20", utv=True), sobytie())
    d = [T("2020-04-01")]
    assert DR.phat(e, d)[0][0] == 0.5  # исход BBB известен с 20.04 — на 01.04 его нет
    with monkeypatch.context() as mp:
        mp.setattr(DR, "iskhody_izvestny", lambda X, d: np.ones(len(d), bool))
        assert DR.phat(e, d)[0][0] == pytest.approx(3 / 4)  # мутант: в p̂ входят оба исхода — известный ответ нарушен


def test_mutaciya_g_dvojnoj_schet_posle_izvestnosti_resheniya_lovitsya(monkeypatch):
    e = E(sobytie())
    i = DATY.index(T("2020-05-04"))
    assert term(e)["term"][i] == 0.0  # решение известно с 02.05 — слагаемое Др не действует, считает D1
    with monkeypatch.context() as mp:
        mp.setattr(DR, "aktivno", lambda R, X, d: R <= d)
        assert term(e)["term"][i] > 0.0  # мутант: слагаемое остаётся — двойной счёт с D1
