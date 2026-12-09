"""Круг 17, часть В (Z32, К20): объём основной сессии и признак «всплеск объёма» (`obem`). Известные ответы на синтетике: u_d «в лоб» (окно 22 предыдущих торговых дней, день d не входит, медиана), расширяющийся квантиль 0,90 по всем бумагам и датам ≤ d
(против `numpy.quantile` на каждую дату), строгое «выше», контроль со сдвигом 250 дат; «u, q и признак на d не меняются при подмене объёма с датой > d» (синтетика и настоящие ряды, три даты);
мутации (а) квантиль по всей выборке, (б) медиана включает день d, (г) объём дня d + 1 вместо d; условие карточки и независимый пересчёт u для бумаги и даты из исходных свечей."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import obem as OB

DATY = ("2019-09-13", "2022-01-24", "2025-04-15")


def sint(n=330, tickers=("A", "B", "C"), seed=0):
    """Объёмы: бумага × будни подряд, ln-нормальные, с редкими всплесками."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-01", periods=n)
    rows = []
    for t in tickers:
        v = np.exp(rng.normal(12, 0.4, n)) * np.where(rng.random(n) < 0.08, 4.0, 1.0)
        rows += [dict(ticker=t, date=cal[i], vol=float(v[i]), n_barov=52) for i in range(n)]
    return pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True)


# ---- известные ответы -------------------------------------------------------------------------------------------------------------------------
def test_u_v_lob_okno_22_predydushchih_dnej_bez_dnya_d():
    V = pd.DataFrame(dict(ticker="A", date=pd.bdate_range("2018-01-01", periods=60), vol=np.arange(1.0, 61.0), n_barov=52))
    u = OB.u_ryad(V)["u"].to_numpy()
    assert np.isnan(u[:22]).all() and np.isfinite(u[22:]).all()  # 22 предыдущих дня нужны целиком: подстановок нет
    i = np.arange(22, 60)  # v_j = j + 1: значения окна i − 21 … i, медиана (i − 21 + i)/2
    np.testing.assert_allclose(u[22:], np.log((i + 1) / (i - 10.5)), rtol=1e-13)


def test_okno_ryad_kazhdoj_bumagi_otdelno_i_obem_nol_daet_nan():
    V = sint(60, ("A", "B"))
    a = OB.u_ryad(V)  # окно бумаги B не зависит от бумаги A, идущей в ленте раньше
    b = OB.u_ryad(V[V["ticker"] == "B"].reset_index(drop=True))
    np.testing.assert_array_equal(a[a["ticker"] == "B"]["u"].to_numpy(), b["u"].to_numpy())
    V2 = V.copy()
    V2.loc[(V2["ticker"] == "A") & (V2["date"] == V2["date"].iloc[30]), "vol"] = 0.0
    u = OB.u_ryad(V2)
    assert np.isnan(u[(u["ticker"] == "A") & (u["date"] == V2["date"].iloc[30])]["u"]).all()  # нулевой объём — u не определён, не подставляется


def test_kvantil_rasshiryayushchijsya_po_vsem_bumagam_i_datam_do_d_vklyuchitelno():
    V = sint()
    U = OB.u_ryad(V)
    q = OB.kvantili(U)
    for d in U["date"].drop_duplicates().iloc[[0, 22, 23, 24, 100, 200, 329]]:
        x = U[(U["date"] <= d)]["u"].dropna().to_numpy()
        if len(x):
            assert abs(q[d] - np.quantile(x, 0.9)) < 1e-12  # значения даты d всех бумаг входят, более поздних нет
        else:
            assert np.isnan(q[d])
    assert OB.KVANTIL == 0.90


def test_vsplesk_strogo_vyshe_kvantilya(monkeypatch):
    d = pd.Timestamp("2020-01-02")
    U0 = pd.DataFrame(dict(ticker=[f"T{i:02d}" for i in range(11)], date=d, vol=1.0, u=np.arange(11.0)))  # 0…10: квантиль 0,90 ровно 9
    monkeypatch.setattr(OB, "u_ryad", lambda V: U0.copy())
    P = OB.priznak(U0)
    assert (P["q"] == 9.0).all() and P["vsplesk"].tolist() == [0] * 10 + [1]  # u = 9 ровно на квантиле — не всплеск; u = 10 — всплеск


def test_kontrol_sdvig_250_datam_bumagi_tsiklicheski():
    V = sint()
    P = OB.priznak(V)
    assert OB.SDVIG_KONTROL == 250
    for t, g in P.groupby("ticker"):
        f, k = g["vsplesk"].to_numpy(), g["vsplesk_k"].to_numpy()
        np.testing.assert_array_equal(k, f[(np.arange(len(f)) - 250) % len(f)])
    assert (P["vsplesk"] != P["vsplesk_k"]).any() and P["vsplesk"].sum() > 5  # признак не вырожден, контроль отличается


# ---- утечка и мутации (синтетика) ---------------------------------------------------------------------------------------------------------------
def test_utechka_sintetika_u_q_priznak_na_d_ne_menyayutsya():
    V = sint()
    for d in ("2018-07-02", "2018-10-15", "2019-02-01"):
        assert OB.sdvig_utechka(V, [d]) == 0.0
    W = OB.podmenit_posle(V, "2018-10-15")
    assert (W["vol"] != V["vol"]).sum() > 0 and W[W["date"] <= "2018-10-15"]["vol"].equals(V[V["date"] <= "2018-10-15"]["vol"])  # подмена не вхолостую и только после d


def test_mutaciya_a_kvantil_po_vsej_vyborke_lovitsya(monkeypatch):
    V = sint()
    with monkeypatch.context() as mp:
        mp.setattr(OB, "kvantili", lambda U, p=OB.KVANTIL: pd.Series(float(np.nanquantile(U["u"], p)), index=sorted(U["date"].unique())))
        assert OB.sdvig_utechka(V, ["2018-10-15"]) > 0  # квантиль строки ≤ d зависит от объёма после d


def test_mutaciya_b_mediana_vklyuchaet_den_d_lovitsya_izvestnym_otvetom(monkeypatch):
    V = pd.DataFrame(dict(ticker="A", date=pd.bdate_range("2018-01-01", periods=60), vol=np.arange(1.0, 61.0), n_barov=52))
    i = np.arange(22, 60)
    want = np.log((i + 1) / (i - 10.5))  # известный ответ: окно из 22 предыдущих дней, d не входит (v_j = j + 1)
    np.testing.assert_allclose(OB.u_ryad(V)["u"].to_numpy()[22:], want, rtol=1e-13)
    with monkeypatch.context() as mp:
        mp.setattr(OB, "okno_mediany", lambda v: v.rolling(OB.OKNO, min_periods=OB.OKNO).median())
        u = OB.u_ryad(V)["u"].to_numpy()
    assert np.isfinite(u[21]) and not np.allclose(u[22:], want, rtol=1e-6)  # мутант: окно с днём d — u определён на день раньше и числа другие (медиана i − 9,5)
    np.testing.assert_allclose(u[22:], np.log((i + 1) / (i - 9.5)), rtol=1e-13)


def test_mutaciya_g_obem_dnya_d_plyus_1_lovitsya(monkeypatch):
    V = sint()
    with monkeypatch.context() as mp:
        mp.setattr(OB, "obem_dnya", lambda v: v.shift(-1))
        assert OB.sdvig_utechka(V, ["2018-10-15"]) > 0  # u_d зависит от объёма следующего дня


# ---- настоящие ряды ----------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def V_real():
    return OB.dnevnoj_obem()


def test_uslovie_17_bumag_obem_osnovnoj_sessii_est_na_vseh_strokah_paneli():
    u = pd.read_csv(OB.OUT_T / "USLOVIE_V.csv")
    assert sorted(u["ticker"]) == sorted(OB.TICKERS) and len(u) == 17
    assert (u["strok_paneli"] == u["strok_s_obemom"]).all() and (u["dnej_obem_nol"] == 0).all() and u["strok_paneli"].sum() == 48475
    assert (u["data_s"] <= "2015-01-20").all() and (u["data_po"] == "2026-02-03").all()  # охват 2015…03.02.2026 (IRAO торгуется с 20.01.2015)


def test_dannye_do_3_fevralya_2026_i_bez_pozdnih_dat(V_real):
    assert V_real["date"].min() >= pd.Timestamp("2015-01-01") and V_real["date"].max() == pd.Timestamp("2026-02-03") and V_real["vol"].gt(0).all()


def test_nezavisimyj_pereschet_u_iz_ishodnyh_svechej(V_real):
    """u для SBER и LKOH на несколько дат — из баров напрямую (pandas по сырому файлу), без кода `obem`."""
    P = OB.priznak(V_real).set_index(["ticker", "date"])
    for t, d in (("SBER", "2019-09-13"), ("LKOH", "2022-01-24"), ("SBER", "2025-04-15"), ("MOEX", "2026-01-20")):
        b = pd.read_parquet(OB.BARY / f"{t}.parquet", columns=["begin", "volume"])
        b = b[(b["begin"] >= "2015-01-01") & (b["begin"] < "2026-02-04")]
        b = b[(b["begin"].dt.hour * 60 + b["begin"].dt.minute >= 600) & (b["begin"].dt.hour * 60 + b["begin"].dt.minute < 1120)]
        dd = b.groupby(b["begin"].dt.normalize())["volume"].sum()
        i = dd.index.get_loc(pd.Timestamp(d))
        want = np.log(dd.iloc[i] / np.median(dd.iloc[i - 22:i].to_numpy()))
        assert abs(P.loc[(t, pd.Timestamp(d)), "u"] - want) < 1e-12


def test_utechka_nastoyashchie_ryady_tri_daty(V_real):
    assert OB.sdvig_utechka(V_real, DATY) == 0.0


def test_mutaciya_a_g_na_nastoyashchih_ryadah_lovyatsya(monkeypatch, V_real):
    with monkeypatch.context() as mp:
        mp.setattr(OB, "kvantili", lambda U, p=OB.KVANTIL: pd.Series(float(np.nanquantile(U["u"], p)), index=sorted(U["date"].unique())))
        assert OB.sdvig_utechka(V_real, ["2022-01-24"]) > 0
    with monkeypatch.context() as mp:
        mp.setattr(OB, "obem_dnya", lambda v: v.shift(-1))
        assert OB.sdvig_utechka(V_real, ["2022-01-24"]) > 0


def test_dolya_vspleska_okolo_10_procentov_i_kontrol_otlichaetsya(V_real):
    P = pd.read_parquet(OB.OUT_D / "PRIZNAK_OB.parquet")
    assert 0.09 < P["vsplesk"].mean() < 0.12 and (P["vsplesk"] != P["vsplesk_k"]).mean() > 0.1
    assert P[P["u"].isna()]["vsplesk"].eq(0).all()  # u не определён (первые 22 дня бумаги) — не всплеск
