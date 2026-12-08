"""Лист Е круга 3 (Z06, К06): второй уровень E1 / E2 / E-ср — известные ответы, утечка (синтетика и настоящие ряды), мутации, контроль к2, пустой и дырявый вход."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from models_v2.gl3v.gibrid import krug3_e as K, metr, pravila_e as E

PR = E.PRIZNAKI


def sint(n=900, nastr=0.8, seed=0):
    """17 бумаг × n дней с 2017-01-02, цель на следующий торговый день; rv = Б·exp(nastr·x_d)·шум, x_d — s_rynok_otkl даты (общий для бумаг); гэпов нет."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2017-01-02", periods=n + 1)
    x = rng.normal(size=n)
    rows = []
    for i in range(17):
        f = 1e-4 * np.exp(rng.normal(0, 0.05, size=(n, 3)))
        B = np.exp(np.log(f).mean(axis=1))
        rv = B * np.exp(nastr * x + rng.normal(0, 0.2, size=n))
        d = pd.DataFrame(dict(ticker=f"T{i:02d}", date=cal[:n], tp=cal[1:], rv=rv, f_harj=f[:, 0], f_lgbm=f[:, 1], f_xgb=f[:, 2], div_s_gap_tp=0.0, div_s_g2=0.0))
        for c in PR:
            d[c] = rng.normal(size=n)
        d["s_rynok_otkl"] = x
        d["dow_tp"] = cal[1:].dayofweek.to_numpy().astype(float)
        for c in ("vyh_d", "vyh_tp", "div_s_okno", "cbr_okno", "s_skachok_flag"):
            d[c] = 0.0
        rows.append(d)
    return E.vhod(pd.concat(rows, ignore_index=True))


@lru_cache(maxsize=None)
def real(h: int):
    return K.stroki(h)


# ---- основа и признаки: известные ответы ---------------------------------------------------------------------------------------------------
def test_osnova_geometricheskoe_srednee_plyus_g2_tolko_na_gape():
    d = sint(n=30).iloc[:3].copy()
    d[["f_harj", "f_lgbm", "f_xgb"]] = [[2e-4, 1e-4, 1e-4], [1e-4, 1e-4, 1e-4], [4e-4, 1e-4, 1e-4]]
    d["div_s_gap_tp"], d["div_s_g2"] = [0.0, 1.0, 1.0], [9.0, 5e-4, 0.0]
    B = E.osnova(d)
    assert B == pytest.approx([2 ** (1 / 3) * 1e-4, 1e-4 + 5e-4, 4 ** (1 / 3) * 1e-4], rel=1e-12)  # g² без гэпа (строка 0) не входит


def test_priznaki_poryadok_i_ln_f_minus_ln_B():
    d = sint(n=30).iloc[:2].copy()
    d[["f_harj", "f_lgbm", "f_xgb"]] = [[2e-4, 1e-4, 1e-4], [8e-4, 1e-4, 1e-4]]
    B = E.osnova(d)
    X = E.priznaki(d, B)
    assert X.shape == (2, 19) and len(E.IMENA_X) == 19 and E.IMENA_X[3] == "ln_B" and E.IMENA_X[4:] == PR
    assert X[0, 0] == pytest.approx(np.log(2e-4) - np.log(B[0]), rel=1e-12) and X[0, 3] == pytest.approx(np.log(B[0]), rel=1e-12)
    assert X[1, 0] == pytest.approx(np.log(8.0) * 2 / 3, rel=1e-12) and X[1, 1] == pytest.approx(-np.log(8.0) / 3, rel=1e-12)
    assert X[:, 4:].tolist() == d[list(PR)].to_numpy().tolist()


def test_obuchenie_granica_31_dekabrya_predydushchego_goda():
    tp = np.array(["2018-12-31", "2019-01-01", "2019-06-03", "2018-12-28"], dtype="datetime64[ns]")
    assert E.obuchenie(tp, 2019).tolist() == [True, False, False, True]  # строка с tp в году Y не входит в обучение года Y
    assert E.obuchenie(tp, 2018).tolist() == [False, False, False, False]


# ---- E1: известный ответ -----------------------------------------------------------------------------------------------------------------
def test_e1_protiv_nezavisimoj_minimizacii_scipy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1500, 4)) * [1.0, 3.0, 0.5, 1.0] + [0.0, 5.0, -2.0, 1.0]
    y = np.exp(0.4 * X[:, 0] - 0.1 * X[:, 1] + rng.normal(0, 0.5, 1500))
    mod = E.fit_e1(X, y)
    Z = (X - X.mean(0)) / X.std(0)

    def cel(b):  # средний QLIKE + α/2·‖β‖², свободный член не штрафуется — определение sklearn.GammaRegressor
        eta = b[0] + np.einsum("ij,j->i", Z, b[1:])
        return float(np.mean(y * np.exp(-eta) + eta) + 0.5 * E.ALPHA_E1 * np.sum(b[1:] ** 2))
    b = minimize(cel, np.zeros(5), method="BFGS", options=dict(gtol=1e-10)).x
    assert mod["m"].coef_ == pytest.approx(b[1:], abs=1e-5) and mod["m"].intercept_ == pytest.approx(b[0], abs=1e-5)
    assert E.predict_e1(mod, X[:10]) == pytest.approx(np.exp(b[0] + Z[:10] @ b[1:]), rel=1e-5)


def test_e1_izvestnye_koefficienty_bez_shtrafa_i_shtraf_szhimaet():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(8000, 3)) * [1.0, 2.0, 1.0]
    y = np.exp(0.5 * X[:, 0] - 0.2 * X[:, 1]) * rng.gamma(80.0, 1 / 80.0, 8000)
    m0 = E.fit_e1(X, y, alpha=1e-9)["m"]
    assert m0.coef_ / np.array([1.0, 2.0, 1.0]) == pytest.approx([0.5, -0.2, 0.0], abs=0.02)  # коэффициенты в исходных единицах
    m1 = E.fit_e1(X, y)["m"]  # α = 1: стягивание к нулю
    assert np.abs(m1.coef_[0]) < 0.8 * np.abs(m0.coef_[0]) and np.sign(m1.coef_[0]) == np.sign(m0.coef_[0])


def test_e1_dyry_nan_ne_vliyayut_na_obuchenie_i_daut_mnozhitel_1():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 3))
    y = np.exp(0.3 * X[:, 0]) * rng.gamma(30.0, 1 / 30.0, 600)
    Xn = X.copy()
    Xn[::7, 1] = np.nan
    ok = np.isfinite(Xn).all(axis=1)
    a, b = E.fit_e1(Xn, y), E.fit_e1(X[ok], y[ok])
    assert a["m"].coef_ == pytest.approx(b["m"].coef_, abs=1e-12) and (E.predict_e1(a, Xn)[~ok] == 1.0).all()
    assert E.fit_e1(np.full((5, 2), np.nan), np.ones(5)) is None and (E.predict_e1(None, X) == 1.0).all()


# ---- E2: известный ответ -----------------------------------------------------------------------------------------------------------------
def test_e2_izvestnyj_mnozhitel_i_srednee_v_logarifmah():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(6000, len(E.IMENA_X)))
    y = np.where(X[:, 7] > 0, 2.0, 0.5) * np.exp(rng.normal(0, 0.1, 6000))
    mods = E.fit_e2(X, y)
    Xt = rng.normal(size=(400, len(E.IMENA_X)))
    m = E.predict_e2(mods, Xt)
    assert np.median(m[Xt[:, 7] > 0.5]) == pytest.approx(2.0, rel=0.1) and np.median(m[Xt[:, 7] < -0.5]) == pytest.approx(0.5, rel=0.1)
    cols = [mm.predict(pd.DataFrame(Xt, columns=list(E.IMENA_X))) for mm in mods]
    assert len(mods) == 3 and [mm.get_params()["random_state"] for mm in mods] == [42, 43, 44]
    assert m == pytest.approx(np.exp(np.mean(np.log(cols), axis=0)), rel=1e-12)  # среднее в логарифмах, не арифметическое
    assert np.abs(m - np.mean(cols, axis=0)).max() > 1e-6


def test_e2_nan_priznak_ne_padaet_i_nulevoj_rv_ne_lomaet_obuchenie():
    d = sint(n=700)
    d.loc[d.index[::11], "s_ur252"] = np.nan
    d.loc[d.index[5], "rv"] = 0.0  # нулевой rv: y = 0 — строка не входит в обучение (гамма-потеря требует y > 0)
    it = E.schitat(d, (2018, 2019))
    assert np.isfinite(it.F["E_sr"]).all() and (it.F["E_sr"] > 0).all()


# ---- сборка: основа, E-ср, 2017, пустой вход ---------------------------------------------------------------------------------------------------
def test_e_sr_geometricheskoe_srednee_B_E1_E2_i_2017_ravno_B():
    d = sint()
    it = E.schitat(d, (2018, 2019))
    F, god = it.F, d["date"].dt.year.to_numpy()
    assert F["E_sr"] == pytest.approx((F["B"] * F["E1"] * F["E2"]) ** (1 / 3), rel=1e-12)
    assert (F["E1"][god == 2017] == F["B"][god == 2017]).all() and (F["E_sr"][god == 2017] == F["B"][god == 2017]).all()
    assert np.abs(F["E_sr"][god == 2018] / F["B"][god == 2018] - 1).max() > 1e-3  # 2018 год обучен на 2017
    assert (god > 2019).sum() > 0 and (F["E2"][god > 2019] == F["B"][god > 2019]).all()  # годы вне `gody` — Б


def test_obuchenie_modeli_goda_tolko_tp_do_31_dekabrya_i_t2019_na_obshchem_progone(monkeypatch):
    zapisi = []
    fit = E.fit_e1
    monkeypatch.setattr(E, "fit_e1", lambda X, y, **kw: (zapisi.append(len(y)), fit(X, y, **kw))[1])
    (df, dt) = real(5)
    E.schitat(dt, (2019,))
    n_full = int(((df["tp"] <= "2018-12-31") & (df["date"].dt.year <= 2018)).sum())
    assert zapisi == [n_full]  # модель 2019 для теста 2019 обучена на тех же строках 2017–2018 общего прогона (tp ≤ 31.12.2018)


def test_pustoj_vhod_i_bez_gruppy_obucheniya():
    d = sint(n=40)
    it = E.schitat(d, (2018, 2019))  # данных 2017 года меньше года, обучение возможно, но 2018–2019 строк нет
    assert (it.F["E_sr"] == it.F["B"]).all()
    e = E.schitat(d.iloc[0:0], (2018,))
    assert all(len(v) == 0 for v in e.F.values())


# ---- утечка и мутации ------------------------------------------------------------------------------------------------------------------
def test_utechka_sintetika_net_i_mutaciya_tp_goda_Y_v_obuchenie_lovitsya(monkeypatch):
    d = sint()
    daty = ["2018-07-02", "2019-03-15"]
    assert E.utechka(d, daty) == 0.0
    monkeypatch.setattr(E, "obuchenie", lambda tp, god: np.asarray(tp, "datetime64[ns]") <= np.datetime64(f"{god}-12-31", "ns"))  # в обучение года Y попали строки с tp в году Y
    assert E.utechka(d, daty) > 1e-9


def test_utechka_priznak_iz_budushchego_lovitsya(monkeypatch):
    d = sint(n=500)
    orig = E.priznaki

    def budushchee(dd, B):
        X, t = orig(dd, B), dd["ticker"].to_numpy()
        out = X.copy()
        for k in np.unique(t):
            ix = np.flatnonzero(t == k)
            out[ix] = np.roll(X[ix], -1, axis=0)  # признаки следующего дня
        return out
    monkeypatch.setattr(E, "priznaki", budushchee)
    assert E.utechka(d, ["2018-07-02"]) > 1e-9


def test_utechka_nastoyashchie_ryady_h5_dve_daty_i_mutaciya(monkeypatch):
    df = real(5)[0]
    daty = ["2018-07-02", "2021-03-15"]
    assert E.utechka(df, daty) == 0.0
    monkeypatch.setattr(E, "obuchenie", lambda tp, god: np.asarray(tp, "datetime64[ns]") <= np.datetime64(f"{god}-12-31", "ns"))
    assert E.utechka(df, daty) > 1e-9


def test_utechka_nastoyashchie_ryady_h22_dve_daty():
    assert E.utechka(real(22)[0], ["2018-07-02", "2021-03-15"]) == 0.0


# ---- контроль к2 ------------------------------------------------------------------------------------------------------------------------
def test_sdvig_k2_250_strok_vnutri_bumagi_tsiklicheski():
    d = sint(n=300)
    X = E.priznaki(d, E.osnova(d))
    S = E.sdvig_priznakov(X, d["ticker"])
    t = d["ticker"].to_numpy()
    for k in ("T00", "T07"):
        ix = np.flatnonzero(t == k)
        assert (S[ix][250:] == X[ix][:50]).all() and (S[ix][:250] == X[ix][50:]).all()  # строка i получает строку i − 250 (циклически)
        assert np.sort(S[ix][:, 5]).tolist() == np.sort(X[ix][:, 5]).tolist()  # распределение сохранено
    assert E.SDVIG_K2 == 250 and (S != X).any()


def test_kontrol_k2_unichtozhaet_vyigrysh_na_sintetike():
    d = sint()
    P, Pk = E.schitat(d, (2018, 2019, 2020)).panel(), E.schitat(d, (2018, 2019, 2020), E.SDVIG_K2).panel()
    B, m, k = (metr.m17(P, "f_B", (2018, 2020)), metr.m17(P, "f_E_sr", (2018, 2020)), metr.m17(Pk, "f_E_sr", (2018, 2020)))
    assert m < 0.5 * B  # у настоящих признаков выигрыш есть (в синтетике rv = Б·exp(0,8·x))
    assert B - k < 0.2 * (B - m)  # на сдвинутых остаётся только поправка уровня (среднее rv/Б ≠ 1), связь с состоянием разрушена


# ---- настоящие ряды: основа и таблицы -----------------------------------------------------------------------------------------------------
def test_osnova_B_ravna_krugu_2_i_h22_ravna_A2():
    for h, e in ((1, 0.3268), (5, 0.6130), (22, 0.7978)):
        Pf = E.schitat(real(h)[0], ()).panel()
        assert metr.m17(Pf, "f_B", (2017, 2025)) == pytest.approx(e, abs=5e-5)
    P22 = E.schitat(real(22)[0], ()).panel()
    assert P22["f_B"].to_numpy() == pytest.approx(P22["f_A2"].to_numpy(), rel=1e-12)  # на h22 слой D1 пуст (строгое правило)


def test_istoriya_2018_t2019_ravna_full():
    df, dt = real(1)
    a, b = E.schitat(df, (2018,)), E.schitat(dt, (2018,))
    ia, ib = (df["date"].dt.year == 2018).to_numpy(), (dt["date"].dt.year == 2018).to_numpy()
    assert ia.sum() == ib.sum() > 0 and all((a.F[k][ia] == b.F[k][ib]).all() for k in a.F)


def test_ryady_E_sr_loss_nezavisimo_ravna_m17_iz_REZ():
    rez = pd.read_csv(K.OUT_T / "REZ.csv")
    for h in K.GOR:
        for per in ("full", "T2019"):
            d = pd.read_parquet(K.OUT_D / f"E_sr_{per}_h{h}.parquet")
            e = rez[(rez["h"] == h) & (rez["period"] == per) & (rez["pravilo"] == "E_sr")]["m17"].iloc[0]
            r = d["rv"] / d["f"]
            assert (d["loss"] - (r - np.log(r) - 1)).abs().max() < 1e-12 and d.groupby("ticker")["loss"].mean().mean() == pytest.approx(e, abs=1e-9)


def test_planki_znak_i_chislo_strok():
    rez = pd.DataFrame(dict(pravilo="E_sr", period=["full", "T2019"] * 3, h=[1, 1, 5, 5, 22, 22], m17=[0.29, 0.2, 0.59, 0.28, 0.69, 0.3],
                            ot_luchshej=[-1.0, -1, -1, -1, -1, 1.0], ot_celi=[-1.0] * 6))
    zn = pd.DataFrame(dict(period="full", h=[1, 5, 22], p2=[0.001, 0.02, 0.005]))
    p = K.planki(rez, zn).set_index("planka")["vypolneno"].tolist()
    assert p == [5, 3, 2, 6]  # 0: пять из шести; 1: 0,29 ≤ 0,300, 0,59 ≤ 0,600, 0,69 ≤ 0,700; 2: p 0,02 не ниже 0,01; 3: все цели
