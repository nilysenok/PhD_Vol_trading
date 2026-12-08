"""Круг 13 (Z23, К16): Дд — дополнение дивидендного набора двумя событиями (IRAO 31.05.2018, OGKB 09.07.2018). Тест дополнения падает без него (флаги гэпа у двух событий: по одной строке на событие на h1 и h5, на h22 ноль);
прежние события без изменений (до 1e-12, вне окон новых событий и независимый пересчёт цикла по событиям); строгая известность max(announce_pit, реестр − 10 дней); известные ответы g и g² на синтетике; «флаги на d не меняются при подмене данных после d»;
мутации (а) событие известно раньше `announce_pit` файла (или раньше реестр − 10 дней), (б) дополнение меняет g прежних событий."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_dop as DD, div_polnyj_tabl as DPT

NOVYE = {"IRAO": pd.Timestamp("2018-05-31"), "OGKB": pd.Timestamp("2018-07-09")}


@pytest.fixture(scope="module")
def ktx():
    return DD.kontekst()


@pytest.fixture(scope="module")
def ktx0():
    return DD.kontekst(dop=False)


def chisla(per, h, k):
    p = DD.panel(per, h)
    return DD.sravnit(p, DD.posle(p, k))


# ---- тест дополнения: падает без него ---------------------------------------------------------------------------------------------------------
def test_dopolnenie_flagi_gepa_po_odnoj_stroke_na_sobytie_h1_h5_i_nol_h22(ktx):
    for h, izm, ozhid in ((1, 2, 1), (5, 10, 1), (22, 12, 0)):
        c = chisla("full", h, ktx)
        assert (c["novye_gap_IRAO"], c["novye_gap_OGKB"], c["novye_gap_drugie"]) == (ozhid, ozhid, 0), h  # h22: строгая известность — флага гэпа нет
        assert c["n_izmenilos"] == c["n_v_okne_novyh"] == izm, h  # изменились ровно строки окон двух событий
        assert (c["summa_g2_novyh_gap"] == 0.0) if h == 22 else (c["summa_g2_novyh_gap"] > 0)


def test_bez_dopolneniya_stolbcy_ravny_panelyam_i_novyh_flagov_net(ktx0):
    """Падение без дополнения: тот же тест, набор без двух событий — новых флагов нет, ничего не изменилось."""
    assert len(ktx0["raw"]) == len(DD.syrye(False))
    for h in (1, 5, 22):
        c = chisla("full", h, ktx0)
        assert (c["novye_gap_IRAO"], c["novye_gap_OGKB"], c["n_izmenilos"]) == (0, 0, 0), h


def test_nabor_239_sobytij_daty_gepa_i_strogaya_izvestnost(ktx, ktx0):
    assert len(ktx["raw"]) == len(ktx0["raw"]) + 2
    ev = DD.s_gap(DD.dopolnenie(), ktx["cal"]).set_index("ticker")
    assert {t: ev.loc[t, "gap"] for t in NOVYE} == NOVYE
    assert ev.loc["IRAO", "announce_pit"] == pd.Timestamp("2018-05-22") and ev.loc["OGKB", "announce_pit"] == pd.Timestamp("2018-06-30")  # max(рекомендация, реестр − 10 дней)
    assert ev.loc["IRAO", "dps"] == pytest.approx(0.130383141762452) and ev.loc["OGKB", "dps"] == pytest.approx(0.016319020075)  # значения из файла


def test_prezhnie_sobytiya_bez_izmenenij_vse_devyat_faylov(ktx):
    for per in ("full", "T2019", "Y2026"):
        for h in (1, 5, 22):
            c = chisla(per, h, ktx)
            assert c["n_izmenilos_vne_okon"] == 0 and c["max_otlichie_vne_okon"] <= 1e-12, (per, h)  # вне окон новых событий столбцы равны панели
    p = DD.panel("full", 5)
    n = DD.posle(p, ktx)
    assert DD.proverit(pd.DataFrame([dict(period="full", h=5, **DD.sravnit(p, n))])) == []


def test_nezavisimyj_pereschet_ciklom_po_sobytiyam_sovpadaet(ktx):
    """`div_polnyj_tabl.ozhidaemye` (цикл по событиям, не слияние) на дополненном наборе даёт те же столбцы (до 1e-12), h5 и h22."""
    close = ktx["close"].set_index(["ticker", "date"])["close"]
    ev = DD.s_gap(ktx["raw"], ktx["cal"])
    for h in (5, 22):
        p = DD.panel("full", h)
        n = DD.posle(p, ktx)
        o = DPT.ozhidaemye(p, ev, close, "div_s_")
        for c in DD.STOLBCY:
            np.testing.assert_allclose(n[c].to_numpy(float), o[c].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)


def test_okno_stroki_h22_ot_strogoj_izvestnosti(ktx):
    """IRAO: известность вт 22.05.2018 → даты 22, 23, 24, 25, 28, 29, 30.05 (7); OGKB: известность сб 30.06.2018 → 02–06.07.2018 (5); гэп — 31.05 и 09.07."""
    p = DD.panel("full", 22)
    n = DD.posle(p, ktx)
    w = n[n["novoe"] == 1]
    assert w.groupby("ticker").size().to_dict() == {"IRAO": 7, "OGKB": 5}
    assert w[w["ticker"] == "IRAO"]["date"].min() >= pd.Timestamp("2018-05-22") and w[w["ticker"] == "OGKB"]["date"].min() >= pd.Timestamp("2018-06-30")
    assert (w["div_s_okno"] == 1).all() and (w["div_s_gap_tp"] == 0).all()  # окно есть, строки гэпа в тот день нет: слагаемое g² не входит


# ---- синтетика: известные ответы и подмена данных после d ------------------------------------------------------------------------------------
def sint():
    """Две бумаги, горизонты 5 и 25 дат; у A две выплаты с гэпом cal[30]: 2,0 (известна с cal[10]) и 1,0 (с cal[12])."""
    cal = pd.bdate_range("2018-03-01", periods=80)
    close = pd.DataFrame([dict(ticker=t, date=d, close=100.0 + k) for t in ("A", "B") for k, d in enumerate(cal)])
    p = pd.DataFrame([dict(ticker=t, date=cal[i], tp=cal[i + s]) for s in (5, 25) for t in ("A", "B") for i in range(50)])
    ev = pd.DataFrame(dict(ticker=["A", "A"], dps=[2.0, 1.0], announce_pit=[cal[10], cal[12]], gap=[cal[30], cal[30]]))
    return cal, close, p, ev


def oracle(p, ev, close):
    """Столбцы «в лоб»: цикл по строкам и событиям (известность ≤ d < гэп ≤ tp), g = ln(1 − ΣDPS/P_d)."""
    px = close.set_index(["ticker", "date"])["close"]
    out = []
    for r in p.itertuples():
        e = ev[(ev["ticker"] == r.ticker) & (ev["announce_pit"] <= r.date) & (ev["gap"] > r.date) & (ev["gap"] <= r.tp)]
        s = float(e["dps"].sum())
        g = float(np.log1p(-s / px[(r.ticker, r.date)])) if len(e) else 0.0
        out.append((float(len(e) > 0), float((e["gap"] == r.tp).any()), g, g * g))
    return np.array(out)


def test_kolonki_izvestnyj_otvet_okno_gepa_g_i_summa_dvuh_vyplat():
    cal, close, p, ev = sint()
    k = DD.kolonki(p, ev, close)
    np.testing.assert_allclose(k.to_numpy(float), oracle(p, ev, close), rtol=1e-12, atol=1e-15)
    assert k["div_s_okno"].sum() > 0 and k["div_s_gap_tp"].sum() > 0 and (k.loc[p["ticker"] == "B"] == 0).all().all()  # слой не вырожден; у бумаги без событий нули
    r = p.index[(p["ticker"] == "A") & (p["date"] == cal[11]) & (p["tp"] == cal[36])][0]  # к cal[11] известна только первая выплата (2,0)
    assert k.loc[r, "div_s_g"] == pytest.approx(np.log1p(-2.0 / 111.0))
    r = p.index[(p["ticker"] == "A") & (p["date"] == cal[25]) & (p["tp"] == cal[30])][0]  # обе выплаты (3,0), строка гэпа
    assert k.loc[r, "div_s_gap_tp"] == 1 and k.loc[r, "div_s_g"] == pytest.approx(np.log1p(-3.0 / 125.0)) and k.loc[r, "div_s_g2"] == pytest.approx(np.log1p(-3.0 / 125.0) ** 2)


def test_flagi_na_d_ne_menyayutsya_pri_podmene_dannyh_posle_d():
    cal, close, p, ev = sint()
    d = cal[20]
    a = DD.kolonki(p, ev, close)
    close2 = close.assign(close=np.where(close["date"] > d, close["close"] * 1.9, close["close"]))
    ev2 = pd.concat([ev.assign(dps=np.where(ev["announce_pit"] > d, ev["dps"] * 3, ev["dps"])), pd.DataFrame(dict(ticker=["B"], dps=[5.0], announce_pit=[cal[21]], gap=[cal[25]]))], ignore_index=True)
    b = DD.kolonki(p, ev2, close2)
    m = (p["date"] <= d).to_numpy()
    np.testing.assert_array_equal(a[m].to_numpy(), b[m].to_numpy())
    assert np.abs(a[~m].to_numpy() - b[~m].to_numpy()).max() > 0  # подмена вхолостую не идёт: после d столбцы меняются


def test_flagi_nastoyashchih_ryadov_ne_menyayutsya_pri_podmene_posle_d(ktx):
    d = pd.Timestamp("2018-09-14")  # после гэпа OGKB 09.07.2018
    p = DD.panel("full", 5)
    p = p[p["date"] <= pd.Timestamp("2018-12-31")].reset_index(drop=True)
    a = DD.kolonki(p, DD.s_gap(ktx["raw"], ktx["cal"]), ktx["close"])
    raw = ktx["raw"].copy()
    late = np.maximum(raw["announce_pit"], raw["record_date"] - pd.Timedelta(days=10)) > d
    raw.loc[late, "dps"] *= 3.0
    fake = pd.DataFrame(dict(ticker=sorted(p["ticker"].unique()), record_date=d + pd.Timedelta(days=40), dps=0.05, announce_pit=d + pd.Timedelta(days=1)))
    close = ktx["close"].assign(close=lambda x: np.where(x["date"] > d, x["close"] * 1.9, x["close"]))
    b = DD.kolonki(p, DD.s_gap(pd.concat([raw, fake], ignore_index=True), ktx["cal"]), close)
    m = (p["date"] <= d).to_numpy()
    np.testing.assert_array_equal(a[m].to_numpy(), b[m].to_numpy())
    assert (a[~m].to_numpy() != b[~m].to_numpy()).any()


# ---- мутации ------------------------------------------------------------------------------------------------------------------------------------
def test_mutaciya_a_sobytie_izvestno_do_daty_announce_pit_ili_do_reestr_minus_10_lovitsya(ktx, monkeypatch):
    p = DD.panel("full", 22)
    assert DD.sravnit(p, DD.posle(p, ktx))["n_v_okne_novyh"] == 12
    for mut in (lambda raw: raw, lambda raw: raw.assign(announce_pit=raw["record_date"] - pd.Timedelta(days=40))):  # дата рекомендации без утверждения; раньше реестр − 10 дней
        with monkeypatch.context() as mp:
            mp.setattr(DD, "izvestnost", mut)
            n = DD.posle(p, ktx)
        assert DD.sravnit(p, n)["n_v_okne_novyh"] > 12  # окно h22 шире: строки раньше строгой известности (22.05 и 30.06.2018) — тест строк окна падает
        assert n[(n["novoe"] == 1) & (n["ticker"] == "IRAO")]["date"].min() < pd.Timestamp("2018-05-22")


def test_mutaciya_b_dopolnenie_menyaet_g_prezhnih_sobytij_lovitsya(ktx, monkeypatch):
    p = DD.panel("full", 5)
    orig = DD.s_gap

    def plohoj(raw, cal):
        ev = orig(raw, cal)
        return ev.assign(dps=np.where(ev["ticker"] == "LKOH", ev["dps"] * 1.5, ev["dps"]))  # дополнение «заодно» правит сумму прежних событий

    with monkeypatch.context() as mp:
        mp.setattr(DD, "s_gap", plohoj)
        ch = pd.DataFrame([dict(period="full", h=5, **DD.sravnit(p, DD.posle(p, ktx)))])
    assert ch["n_izmenilos_vne_okon"].iloc[0] > 0 and DD.proverit(ch)  # проверка «прежние события без изменений» падает


def test_dubl_sobytiya_dopolneniya_v_strogom_nabore_otkaz():
    s = DD.syrye(False)
    with pytest.raises(ValueError, match="уже есть"):
        DD.syrye(True, strogie=pd.concat([s, DD.dopolnenie().iloc[:1]], ignore_index=True))
