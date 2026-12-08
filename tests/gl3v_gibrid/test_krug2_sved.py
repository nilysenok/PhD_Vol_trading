"""Лист Д круга 2 (Z05, К04): D1, D2, D3, D-мета — известные ответы на синтетике, утечка (синтетика и настоящие ряды), мутации."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug2_sved as K, metr, pravila_d as D, smes as S

SVOD = K.puti.REPO / "docs/issledovaniya/div_sverka_svod.csv"


def sint(n=300, okno_krok=5, cbr_krok=7, rat_okno=3.0, rat_cbr=1.0, rat_pervyj=1.0, seed=0):
    """17 бумаг × n дней, все f = 1e-4 (F⁰ = 1e-4), цель на следующий торговый день; rv = F⁰·ratio·шум; окно D2 — каждый okno_krok-й день, заседание — каждый cbr_krok-й; гэпа нет."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=n + 1)
    rows = []
    for i in range(17):
        for k in range(n):
            okno, cbr = k % okno_krok == 0, k % cbr_krok == 0
            r = float(np.exp(rng.normal(0, 0.05))) * (rat_okno if okno else 1.0) * (rat_cbr if cbr else 1.0) * (rat_pervyj if okno and k == 0 else 1.0)
            rows.append(dict(ticker=f"T{i:02d}", date=cal[k], tp=cal[k + 1], rv=1e-4 * r, f_harj=1e-4, f_lgbm=1e-4, f_xgb=1e-4,
                             d_okno=float(okno), d_gap=0.0, d_g2=0.0, d_cbr=float(cbr)))
    return pd.DataFrame(rows)


def utechka_vyhod(monkeypatch):
    """Мутация «в окно попала строка с tp > d»: известно всё, что наступит в ближайшие 30 дней."""
    monkeypatch.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))


@lru_cache(maxsize=None)
def real(h: int):
    P = pd.read_parquet(K.fajl_r("full", h))
    return P[P["v_m17"]].reset_index(drop=True)


# ---- D1: известный ответ -----------------------------------------------------------------------------------------------------------------
def test_d1_v_urovnyah_izvestnyj_otvet():
    f = D.d1([1e-4, 1e-4, 2e-4], [1, 0, 1], [4e-4, 4e-4, 1e-4])
    assert f.tolist() == pytest.approx([5e-4, 1e-4, 3e-4], rel=1e-14)
    assert abs(np.exp(np.log(1e-4) + 4e-4) - 5e-4) > 1e-4  # мутация «g² к ln F» даёт другое число


def test_d1_otkaz_na_otricatelnom_i_nechisle():
    for g2 in (-1e-4, np.nan):
        with pytest.raises(ValueError):
            D.d1([1e-4], [1], [g2])


def test_d1_dejstvuet_s_pervoj_daty_bez_parametrov():
    df = sint()
    df.loc[(df["ticker"] == "T00") & (df["date"] == df["date"].min()), ["d_gap", "d_g2"]] = [1.0, 2e-4]
    it = D.schitat(df)
    r = it.R.df
    i = int(np.flatnonzero((r["ticker"] == "T00") & (r["date"] == r["date"].min()))[0])
    assert it.F["D1"][i] == pytest.approx(1e-4 + 2e-4, rel=1e-12)
    assert np.delete(it.F["D1"] - it.F["A2"], i).max() == 0.0


# ---- множитель: известный ответ, будущего не видит --------------------------------------------------------------------------------------
def test_mnozhitel_izvestnyj_otvet():
    df = sint(n=120, cbr_krok=10 ** 6)
    R = S.Ryad(df)
    f = np.full(len(df), 1e-4)
    m = D.mnozhitel(R, f, R.df["d_okno"].to_numpy() == 1)
    r = R.df
    for dt in (r["date"].unique()[25], r["date"].unique()[75]):  # дни 25 и 75 кратны 5 — окно D2
        ok = (r["d_okno"] == 1) & (r["date"] == dt)
        n = int(((r["d_okno"] == 1) & (r["tp"] <= dt)).sum())
        mean = (r["rv"] / f)[(r["d_okno"] == 1) & (r["tp"] <= dt)].mean()
        assert n > 0 and m[ok.to_numpy()] == pytest.approx(1 + n / (n + 30) * (mean - 1), rel=1e-12)
    assert (m[(r["d_okno"] == 0).to_numpy()] == 1.0).all()
    assert (m[(r["d_okno"] == 1).to_numpy() & (r["date"] == r["date"].min()).to_numpy()] == 1.0).all()  # прошлых строк нет


def test_mnozhitel_pustaya_maska_i_ravnye_ryady():
    R = S.Ryad(sint(n=30))
    assert (D.mnozhitel(R, np.full(len(R.df), 1e-4), np.zeros(len(R.df), bool)) == 1.0).all()


# ---- вклад и включение --------------------------------------------------------------------------------------------------------------------
def test_vklad_znak_pomogaet_minus():
    R = S.Ryad(sint(n=200))
    _, v_lu = D.vklad_istorii(R, R.rv, 2 * R.rv)  # слой точен, «без слоя» вдвое больше rv: слой помогает
    _, v_hu = D.vklad_istorii(R, 2 * R.rv, R.rv)
    assert np.nanmax(v_lu) < 0 < np.nanmin(v_hu)  # мутация «перепутан знак вклада» поменяла бы эти неравенства


def test_vklyuchen_pravilo_kartochki():
    nk = np.array([125, 126, 126, 126, 500])
    vkl = np.array([-1.0, -1.0, 0.0, np.nan, 1.0])
    assert D.vklyuchen(vkl, nk).tolist() == [False, True, False, False, False]  # до 126 дат — выкл.; нуль, NaN, плюс — выкл.


def test_d_meta_vklyuchaet_poleznyj_d2():
    it = D.schitat(sint(rat_okno=3.0, cbr_krok=10 ** 6))
    r, F = it.R.df, it.F
    pozdno = ((r["d_okno"] == 1) & (r["date"] >= r["date"].unique()[240])).to_numpy()
    assert pozdno.any() and it.mesyatsy["D2_vklyuchen"].iloc[-1] == 1
    assert np.allclose(F["D_meta"][pozdno], F["D2_poverh"][pozdno], rtol=1e-12) and F["D_meta"][pozdno].min() > 2.5e-4  # ≈ 3·F⁰
    P = it.panel()
    assert metr.m17(P, "f_D_meta") < metr.m17(P, "f_D1")


def test_d_meta_vyklyuchaet_vrednyj_d2():
    it = D.schitat(sint(rat_okno=1.0, rat_pervyj=10.0, cbr_krok=10 ** 6))
    assert it.mesyatsy["D2_vklyuchen"].sum() == 0 and it.mesyatsy["vklad_D2"].dropna().iloc[-1] > 0
    assert np.abs(it.F["D2_poverh"] - it.F["D1"]).max() > 1e-5  # слой работает, но его вклад плюс — выключен
    assert (it.F["D_meta"] == it.F["D1"]).all()


def test_d_meta_do_126_dat_tolko_d1():
    it = D.schitat(sint(rat_okno=3.0))
    r = it.R.df
    rano = (it.R.nk[it.R.dj] < S.MIN_ISTORIYA)
    assert rano.any() and (it.F["D_meta"][rano] == it.F["D1"][rano]).all()


# ---- утечка ---------------------------------------------------------------------------------------------------------------------------------
def test_utechka_sintetika_net_i_mutaciya_tp_bolshe_d_lovitsya(monkeypatch):
    df = sint(rat_okno=3.0)
    daty = [df["date"].unique()[200], df["date"].unique()[250]]
    assert D.utechka(df, daty) == 0.0
    utechka_vyhod(monkeypatch)
    assert D.utechka(df, daty) > 1e-6


def test_utechka_nastoyashchie_ryady_dve_daty_i_mutaciya(monkeypatch):
    for h in (5, 22):
        df = D.vhod(real(h))
        assert D.utechka(df, ["2018-07-02", "2021-03-15"]) == 0.0
    utechka_vyhod(monkeypatch)
    assert D.utechka(D.vhod(real(5)), ["2018-07-02", "2021-03-15"]) > 1e-9


# ---- правило известности: строгое, не мягкое и не сырой календарь ---------------------------------------------------------------------------
def test_dividend_tolko_po_strogomu_pravilu_nastoyashchie_ryady(monkeypatch):
    P = real(5)
    assert (P["div_m_gap_tp"] != P["div_s_gap_tp"]).any()  # на h5 правила различаются (163 против 188 строк) — мутация различима
    assert D.proverka_izvestnosti(P, D.vhod(P)) == 0
    monkeypatch.setattr(D, "PREFIKS", "m")  # мутация: div_m_* вместо div_s_*
    assert D.proverka_izvestnosti(P, D.vhod(P)) > 0


def test_d1_ne_beret_dividend_do_izvestnosti(monkeypatch):
    """Строка, где мягкое правило видит гэп, а строгое — нет: прогноз D1 равен основе; при мутации (div_m_*) — выше."""
    P = real(5)
    m = ((P["div_m_gap_tp"] == 1) & (P["div_s_gap_tp"] == 0)).to_numpy()
    assert m.sum() > 0
    it = D.schitat(D.vhod(P))
    assert (it.F["D1"][m] == it.F["A2"][m]).all()
    monkeypatch.setattr(D, "PREFIKS", "m")
    jt = D.schitat(D.vhod(P))
    assert (jt.F["D1"][m] > jt.F["A2"][m]).all()


def test_sintetika_myagkoe_ne_vliyaet_na_strogoe():
    P = real(5).head(400).copy()
    P["div_s_gap_tp"], P["div_s_okno"], P["div_s_g2"] = 0.0, 0.0, 0.0
    P.loc[10, ["div_m_gap_tp", "div_m_okno", "div_m_g2"]] = [1.0, 1.0, 5e-3]
    d = D.vhod(P)
    assert (d["d_gap"] == 0).all() and (d["d_g2"] == 0).all()
    assert D.vhod(P, "m")["d_g2"].iloc[10] == 5e-3


def test_okno_strogoe_izvestno_po_svodu_dividendov():
    """Независимая сверка со сводом: для каждой строки строгого окна есть событие бумаги, известное на d (max(announce_pit, реестр − 10 дней) ≤ d) и ещё не прошедшее."""
    ev = pd.read_csv(SVOD, parse_dates=["record_date", "announce_pit"])
    ev = ev[ev["record_date"] < pd.Timestamp("2026-03-02")]  # отсечка сразу после чтения, как в `t4k1.events.read_svod`
    ev = ev[(ev["godna_korr"].astype(int) == 1) & (ev["dps_rub"] > 0) & ev["announce_pit"].notna()]  # годные события, как в `t4k1.events.read_svod`
    ev = ev.assign(dost=lambda x: np.maximum(x["announce_pit"], x["record_date"] - pd.Timedelta(days=10)))
    for h in (1, 22):
        P = real(h)
        P = P[P["div_s_okno"] == 1][["ticker", "date"]]
        m = P.merge(ev[["ticker", "record_date", "dost"]], on="ticker")
        ok = m[(m["dost"] <= m["date"]) & (m["date"] < m["record_date"] + pd.Timedelta(days=5))].groupby(["ticker", "date"]).size()
        assert len(ok) == len(P)


# ---- основа и единицы -----------------------------------------------------------------------------------------------------------------------
def test_osnova_ravna_krugu_1():
    ra = pd.read_csv(K.K1_DIR / "REZ_A.csv")
    for h in (1, 5, 22):
        it = D.schitat(D.vhod(real(h)))
        e = ra[(ra["h"] == h) & (ra["period"] == "full") & (ra["pravilo"] == "A2")]["m17"].iloc[0]
        assert metr.m17(it.panel(), "f_A2") == pytest.approx(e, abs=1e-9)


def test_edinicy_g2_i_rv_odnogo_masshtaba_mutaciya_g_ne_kvadrat():
    """g² и rv — дисперсия дневной лог-доходности: на строках гэпа медиана rv/g² порядка 1; g без квадрата (мутация) даёт ≈ 0,07 — тест это видит."""
    for h in (1, 5):
        P = real(h)
        P = P[P["div_s_gap_tp"] == 1]
        assert 0.3 < (P["rv"] / P["div_s_g2"]).median() < 3.0
        assert not 0.3 < (P["rv"] / P["div_s_g"].abs()).median() < 3.0


def test_stroki_t2019_istoriya_iz_full_i_2019_iz_t2019():
    (Pf, _), (Pt, d) = K.stroki(1, None, "A2")
    assert Pt["date"].dt.year.min() == 2017 and Pt["date"].dt.year.max() == 2019 and len(Pt) < len(Pf)
    assert len(d) == len(Pt)
