"""Круг 18, часть В (Z37, К21): слой Зн (`pravila_zn`). Условие карточки (цены закрытия основной сессии, 17 бумаг, все строки панели). Известные ответы: r_d «в лоб», z = min(r, 0)/√rv_d, rv_d ≤ 0 — z = 0,
в день известного дивидендного гэпа r = 0, β восстанавливается при rv/f = exp(β·(z − z̄)), «z_d не использует данных позже d» (подмена закрытий и rv дня после d).
Мутации: (в) доходность дня d + 1, (г) день известного гэпа не обнулён, (а) β оценена со строками tp > d, (б) z̄ по всей выборке — каждая ловится."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug18_bvg as K, pravila_l as PL, pravila_zn as PZ

ND = 420


def sint_zakrytiya(seed=1, n=40):
    """Две бумаги, будни подряд: закрытие — случайное блуждание, rvd > 0; (A, 11-я дата) — день известного гэпа с падением цены на 6 %."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-02", periods=n)
    rows = []
    for t in "AB":
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        if t == "A":
            c[10:] *= 0.94
        rows += [dict(ticker=t, date=cal[j], close=c[j], rvd=float(np.exp(rng.normal(np.log(1e-4), 0.3)))) for j in range(n)]
    return pd.DataFrame(rows), cal[10]


def gap_syn(ktx, d_gap):
    return pd.DataFrame(dict(ticker=["A"], date=[d_gap], gap_izv=[True]))


def z_vlob(Z, d_gap):
    out = []
    for t, g in Z.groupby("ticker"):
        r = np.log(g["close"] / g["close"].shift(1)).to_numpy()
        if t == "A":
            r[(g["date"] == d_gap).to_numpy()] = 0.0
        out.append(np.minimum(r, 0.0) / np.sqrt(g["rvd"].to_numpy()))
    return np.concatenate(out)


def test_doxodnost_i_z_vruchnuyu():
    c = pd.Series([100.0, 102.0, 99.0])
    r = PZ.doxodnost(c)
    assert np.isnan(r.iloc[0]) and r.iloc[1] == pytest.approx(np.log(1.02)) and r.iloc[2] == pytest.approx(np.log(99 / 102))
    z = PZ.z_znachenie([np.log(0.98), np.log(1.02), np.log(0.9), -0.03], [4e-4, 1e-4, 0.0, 9e-4])
    np.testing.assert_allclose(z, [np.log(0.98) / 0.02, 0.0, 0.0, -1.0], rtol=1e-12)  # рост — 0; rv_d = 0 — 0
    assert np.isnan(PZ.z_znachenie([np.nan], [1e-4])[0])  # первый день ряда: доходности нет — не число (в ленту не попадает: отказ в `z_stroki`)


def test_z_ryad_obnulyaet_den_izvestnogo_gepa_i_sovpadaet_s_vruchnuyu(monkeypatch):
    Z, dg = sint_zakrytiya()
    monkeypatch.setattr(PZ, "dni_gap", lambda ktx: gap_syn(ktx, dg))
    R = PZ.z_ryad(dict(zn=Z))
    assert R.loc[(R["ticker"] == "A") & (R["date"] == dg), ["r", "z"]].iloc[0].tolist() == [0.0, 0.0]
    assert int(R["gap_izv"].sum()) == 1
    np.testing.assert_allclose(R["z"].to_numpy()[1:], z_vlob(Z, dg)[1:], rtol=1e-12, equal_nan=True)  # первая строка A — NaN


def test_mutaciya_g_den_gepa_ne_obnulen_lovitsya(monkeypatch):
    Z, dg = sint_zakrytiya()
    monkeypatch.setattr(PZ, "dni_gap", lambda ktx: gap_syn(ktx, dg))
    prov = lambda R: bool(R.loc[(R["ticker"] == "A") & (R["date"] == dg), "z"].iloc[0] == 0.0)  # noqa: E731
    assert prov(PZ.z_ryad(dict(zn=Z)))
    with monkeypatch.context() as mp:
        mp.setattr(PZ, "obnulit_gap", lambda r, gap: np.asarray(r, float))
        assert not prov(PZ.z_ryad(dict(zn=Z)))  # падение на 6 % в день гэпа даёт z < 0


def podmena(Z, dd, k=1.9):
    W = Z.copy()
    m = W["date"] > dd
    W.loc[m, "close"] *= k
    W.loc[m, "rvd"] *= 3.7
    return W


def test_z_ne_ispolzuet_dannyh_posle_d_i_mutaciya_v_lovitsya(monkeypatch):
    Z, dg = sint_zakrytiya(n=60)
    monkeypatch.setattr(PZ, "dni_gap", lambda ktx: gap_syn(ktx, dg))
    dd = Z["date"].unique()[30]
    ok = (PZ.z_ryad(dict(zn=Z))["date"] <= dd).to_numpy()
    a, b = PZ.z_ryad(dict(zn=Z))["z"].to_numpy()[ok], PZ.z_ryad(dict(zn=podmena(Z, dd)))["z"].to_numpy()[ok]
    np.testing.assert_array_equal(a, b)
    with monkeypatch.context() as mp:  # (в) доходность дня d + 1
        mp.setattr(PZ, "doxodnost", lambda c: np.log(c.shift(-1) / c))
        a2, b2 = PZ.z_ryad(dict(zn=Z))["z"].to_numpy()[ok], PZ.z_ryad(dict(zn=podmena(Z, dd, 0.5)))["z"].to_numpy()[ok]
    assert np.abs(np.nan_to_num(a2) - np.nan_to_num(b2)).max() > 0.1  # на строке даты d падение закрытия d + 1 вдвое меняет z


def sint_beta(beta0=-0.3):
    """z = −1 в чётные даты и 0 в нечётные (общий для бумаг); Э = Э⁰ случайное; rv = Э·exp(β0·(z − z̄)), z̄ — расширяющееся среднее по строкам date ≤ d."""
    rng = np.random.default_rng(3)
    cal = pd.bdate_range("2017-01-02", periods=ND + 1)
    d = pd.DataFrame([dict(ticker=t, date=cal[j], tp=cal[j + 1], j=j) for t in "ABCD" for j in range(ND)])
    d["E0"] = np.exp(rng.normal(np.log(1e-4), 0.3, len(d)))
    d["z"] = -1.0 * (d["j"] % 2 == 0)
    zbar = d["date"].map(d.groupby("date")["z"].sum().cumsum() / d.groupby("date").size().cumsum())
    d["rv"] = d["E0"] * np.exp(beta0 * (d["z"] - zbar))
    return d


def args(d, z=None, rv=None):
    return (d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), (d["rv"] if rv is None else rv).to_numpy(float), pd.Categorical(d["ticker"]).codes,
            d["E0"].to_numpy(float), d["E0"].to_numpy(float), (d["z"] if z is None else z).to_numpy(float))


@pytest.mark.parametrize("beta0", [-0.3, -0.5])
def test_beta_vosstanavlivaetsya_dlya_z(beta0):
    d = sint_beta(beta0)
    t = PZ.sloj_zn(*args(d))["tab"]
    assert (t["nk"] >= 252).any() and (t["nk"] < 252).any()
    np.testing.assert_allclose(t["param"].to_numpy(), np.where(t["nk"] >= 252, beta0, 0.0), atol=1e-12)  # до 252 известных дат β = 0 (множитель 1), сетка −0,5…0
    assert len(PZ.BETA) == 11 and PZ.BETA[0] == -0.5 and PZ.BETA[-1] == 0.0


def test_beta_do_d_ne_zavisit_ot_strok_tp_bolshe_d_mutaciya_a_i_b(monkeypatch):
    d = sint_beta(-0.3)
    dd = pd.Timestamp(np.sort(d["date"].unique())[330])
    rv2 = d["rv"].where(d["tp"] <= dd, d["E0"] * np.exp(0.6 * (d["z"] + 0.5)))  # после d связь с z обратная
    D = np.sort(d["date"].unique())
    ok = (d["date"] <= dd).to_numpy()
    b0, b1 = PZ.sloj_zn(*args(d))["beta"][D <= dd], PZ.sloj_zn(*args(d, rv=rv2))["beta"][D <= dd]
    assert (b0 == b1).all() and (b0 < 0).any()
    with monkeypatch.context() as mp:  # (а) строки tp > d в оценке β
        mp.setattr(PZ.PN, "chislo_izvestnyh", lambda tp, D_: np.full(len(D_), len(tp)))
        assert (PZ.sloj_zn(*args(d, rv=rv2))["beta"][D <= dd] != PZ.sloj_zn(*args(d))["beta"][D <= dd]).any()
    z2 = d["z"].where(d["date"] <= dd, d["z"] - 2.5)
    assert (PZ.sloj_zn(*args(d))["u"][ok] == PZ.sloj_zn(*args(d, z=z2))["u"][ok]).all()
    with monkeypatch.context() as mp:  # (б) z̄ по всей выборке
        mp.setattr(PZ, "z_proshloe", lambda x, dj, T: np.full(len(x), float(np.mean(x))))
        assert np.abs(PZ.sloj_zn(*args(d))["u"][ok] - PZ.sloj_zn(*args(d, z=z2))["u"][ok]).max() > 0.1


def test_kontrol_zn_sdvig_250_beta_nastoyashchaya():
    d = sint_beta(-0.3).assign(z=lambda x: -np.abs(np.random.default_rng(9).normal(0, 1, len(x))))
    d["rv"] = d["E0"] * np.exp(-0.3 * (d["z"] + 0.8))
    a = args(d)
    L = PZ.sloj_zn(*a)
    K_ = PZ.sloj_zn(*a, sdvig=250, beta=L["beta"])
    np.testing.assert_array_equal(K_["beta"], L["beta"])
    assert np.abs(K_["m"] - L["m"]).max() > 0
    D, dj, _ = PL.kalendar(d["date"], d["tp"])
    z_sdv = np.concatenate([np.roll(d["z"].to_numpy()[(d["ticker"] == t).to_numpy()], 250) for t in "ABCD"])
    np.testing.assert_allclose(K_["u"], z_sdv - PZ.z_proshloe(z_sdv, dj, len(D)), atol=1e-12)


# ---- настоящие данные -----------------------------------------------------------------------------------------------------------------------
def test_uslovie_ceny_zakrytiya_17_bumag_vse_stroki_paneli():
    u = PZ.uslovie()
    assert len(u) == 17 and (u["strok_paneli"] == u["strok_s_zakrytiem"]).all() and (u["strok_paneli"] == u["dnej"]).all()
    assert (u["data_s"] <= "2015-01-20").all() and (u["data_po"] == "2026-02-03").all()
    assert int(u["dnej_rv_nol"].sum()) == 4 and len(u["sha256"].iloc[0]) == 64


def test_real_dni_gepa_obnuleny_i_mutaciya_g_lovitsya(monkeypatch):
    ktx = K.kontekst18()
    g = PZ.dni_gap(ktx)
    g = g[g["ticker"].isin(PZ.OB.TICKERS)]  # в наборе событий есть бумаги вне 17 (GAZP)
    assert len(g) > 100
    R = PZ.z_ryad(ktx)
    x = R.merge(g[["ticker", "date"]], on=["ticker", "date"])
    assert len(x) == len(g) and (x["r"] == 0.0).all() and (x["z"] == 0.0).all()
    with monkeypatch.context() as mp:
        mp.setattr(PZ, "obnulit_gap", lambda r, gap: np.asarray(r, float))
        M = PZ.z_ryad(ktx).merge(g[["ticker", "date"]], on=["ticker", "date"])
    assert (M["z"] < 0).mean() > 0.5  # в день гэпа цена в основном падает: без обнуления z < 0
    assert (R["z"].dropna() <= 0).all()


def test_real_z_na_strokah_lenty_opredelen_i_otkaz_bez_znacheniya():
    ktx = K.kontekst18()
    df = pd.DataFrame(dict(ticker=["SBER", "SBER"], date=pd.to_datetime(["2019-05-14", "2019-05-15"])))
    z = PZ.z_stroki(df, ktx)
    assert np.isfinite(z).all() and (z <= 0).all()
    with pytest.raises(ValueError):
        PZ.z_stroki(df.assign(date=pd.to_datetime(["2019-05-14", "2030-01-01"])), ktx)
