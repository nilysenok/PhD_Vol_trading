"""Круг 4 (Z07, К07): слой С (состояние стресса, вес w, сдвиг к h1, С2) и слой В2 — известные ответы, перебор, мутации (а), (б), (в), (г), плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug4_g4 as G, pravila_p as PP, pravila_s as SS, pravila_v as V, pravila_v2 as V2, smes as S

D0 = pd.Timestamp("2019-01-01")


def mut_b(monkeypatch):
    """Мутация (б): в оценку попали строки с tp > d — известно всё, что наступит в ближайшие 30 дней."""
    monkeypatch.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))


# ---- состояние стресса ------------------------------------------------------------------------------------------------------------------------
def test_kvantil_rastushchij_izvestnyj_otvet_i_tolko_proshloe():
    s = np.random.default_rng(0).normal(size=400)
    q = SS.kvantil_rastushchij(s)
    assert np.isnan(q[:251]).all() and np.isfinite(q[251:]).all()
    for i in (251, 300, 399):
        assert q[i] == pytest.approx(np.quantile(s[: i + 1], 0.95), rel=1e-14)  # по датам ≤ d, включая d
    s2 = s.copy()
    s2[300:] += 50.0
    assert (SS.kvantil_rastushchij(s2)[:300] == q[:300]).all() or np.allclose(SS.kvantil_rastushchij(s2)[:300], q[:300], equal_nan=True)


def test_sostoyanie_dat_ranshe_252_net_i_vspleski(monkeypatch):
    s = np.zeros(400)
    s[100] = 9.0  # до 252 дат стресса нет, как бы велико значение
    s[300] = 9.0
    s[301] = 9.0
    fl = SS.sostoyanie_dat(s + np.random.default_rng(1).normal(0, 1e-3, 400))
    assert not fl[:252].any() and fl[300] and fl[301] and not fl[299]
    # мутация (а): квантиль по всей выборке — флаг в d зависит от будущего
    ok = SS.sostoyanie_dat(np.r_[s[:301], s[301:] + 50.0])[300]
    monkeypatch.setattr(SS, "kvantil_rastushchij", lambda x, q=SS.KVANTIL, m=SS.MIN_DAT: np.full(len(x), np.quantile(x, q)))
    assert ok and not SS.sostoyanie_dat(np.r_[s[:301], s[301:] + 50.0])[300]  # на правке флаг не меняется, на мутации — исчез


def test_flagi_obshchij_dlya_daty_sdvig_i_otkaz():
    cal = pd.bdate_range("2019-01-01", periods=300)
    s = np.random.default_rng(2).normal(size=300)
    s[280] = 20.0
    date = np.repeat(cal, 3)
    fl, dat, fd = SS.flagi(date, np.repeat(s, 3))
    assert fl.reshape(-1, 3)[280].all() and not fl.reshape(-1, 3)[279].any() and len(dat) == 300
    flk, _, fdk = SS.flagi(date, np.repeat(s, 3), 250)
    assert fdk[(280 + 250) % 300] and fdk.sum() == fd.sum()  # циклический сдвиг на 250 дат
    bad = np.repeat(s, 3)
    bad[0] += 1.0
    with pytest.raises(ValueError):
        SS.flagi(date, bad)


# ---- вес w ------------------------------------------------------------------------------------------------------------------------------------
def test_vybor_w_izvestnyj_otvet_odna_stroka_i_granitsy():
    a, b = np.log([1e-4]), np.log([3e-4])
    for z, w in ((np.log(2e-4), (np.log(2e-4) - a[0]) / (b[0] - a[0])), (np.log(5e-5), 0.0), (np.log(9e-4), 1.0)):
        assert SS.vybor_w(a, b, np.array([np.exp(z)]), np.ones(1)) == pytest.approx(w, abs=1e-12)  # минимум rv·e^(−z) + z в z = ln rv
    assert SS.vybor_w(a, a, np.array([2e-4]), np.ones(1)) == 0.0  # быстрый прогноз равен медленному


def test_vybor_w_perebor_minimum_vzveshennogo_qlike():
    """Честная половина: найденный w не хуже 4001 значений на сетке."""
    rng = np.random.default_rng(3)
    a = np.log(1e-4) + rng.normal(0, 0.2, 200)
    b = a + rng.normal(0.15, 0.3, 200)
    rv = np.exp(a + 0.4 * (b - a) + rng.normal(0, 0.5, 200))
    om = rng.uniform(0.5, 1.5, 200)
    om /= om.sum()
    obj = lambda w: float(np.sum(om * (rv * np.exp(-((1 - w) * a + w * b)) + (1 - w) * a + w * b)))  # noqa: E731
    w = SS.vybor_w(a, b, rv, om)
    assert 0.0 < w < 1.0 and obj(w) <= min(obj(x) for x in np.linspace(0, 1, 4001)) + 1e-12


def stroki_s(n_dat=130, n_tick=17, stress_do=60):
    """17 бумаг × n_dat дат; стресс — первые stress_do дат; rv = e^b точно (быстрый прогноз идеален), прогноз h5 = e^a < e^b."""
    cal = pd.bdate_range("2019-01-01", periods=n_dat + 1)
    ti = np.repeat(np.arange(n_tick), n_dat)
    k = np.tile(np.arange(n_dat), n_tick)
    date, tp = cal[:-1][k], cal[1:][k]
    a, b = np.full(len(ti), np.log(1e-4)), np.full(len(ti), np.log(2e-4))
    return ti, date.to_numpy(), tp.to_numpy(), np.exp(b), a, b, k < stress_do


def test_vesa_w_styagivanie_min_strok_i_tolko_izvestnye():
    ti, date, tp, rv, a, b, fl = stroki_s()
    w, wr, n, tab = SS.vesa_w(ti, date, tp, rv, a, b, fl)
    assert (w[np.asarray(date, "datetime64[ns]") < np.datetime64("2019-02-01")] == 0).all()  # n < 100: w = 0
    pos = tab[tab["w"] > 0]
    assert len(pos) and np.allclose(pos["w_syroj"].to_numpy(), 1.0, atol=1e-9)  # rv = e^b: сырой w = 1
    for r in pos.itertuples():
        assert r.w == pytest.approx(1.0 * r.n_izvestnyh / (r.n_izvestnyh + 500), rel=1e-9) and r.n_izvestnyh >= 100
        # n — строки стресса с tp ≤ первой даты месяца: пересчёт напрямую
        d0 = np.datetime64(r.data)
        assert r.n_izvestnyh == int((fl & (np.asarray(tp, "datetime64[ns]") <= d0)).sum())
    assert (pd.Series(w).groupby(pd.DatetimeIndex(date).to_period("M")).nunique() <= 1).all()  # значение месяца общее для всех строк месяца


def test_vesa_w_mutaciya_b_vidna(monkeypatch):
    ti, date, tp, rv, a, b, fl = stroki_s()
    rv2 = np.where(np.asarray(tp, "datetime64[ns]") > np.datetime64("2019-03-15"), rv * 0.2, rv)  # будущие строки подменены
    d = np.datetime64("2019-03-15")
    ok = np.asarray(date, "datetime64[ns]") <= d
    w1 = SS.vesa_w(ti, date, tp, rv, a, b, fl)[0]
    assert np.array_equal(w1[ok], SS.vesa_w(ti, date, tp, rv2, a, b, fl)[0][ok])
    mut_b(monkeypatch)
    assert np.abs(SS.vesa_w(ti, date, tp, rv, a, b, fl)[0][ok] - SS.vesa_w(ti, date, tp, rv2, a, b, fl)[0][ok]).max() > 1e-6


def test_vesa_w_dyra_net_stressa_i_plohie_vhody():
    ti, date, tp, rv, a, b, fl = stroki_s()
    w = SS.vesa_w(ti, date, tp, rv, a, b, np.zeros(len(ti), bool))[0]
    assert (w == 0).all()  # нет строк стресса
    e = SS.vesa_w(ti[:0], date[:0], tp[:0], rv[:0], a[:0], b[:0], fl[:0])
    assert len(e[0]) == 0
    with pytest.raises(ValueError):
        SS.sloj_s(ti, date, tp, rv, np.where(np.arange(len(ti)) == 3, -1.0, 1e-4), np.full(len(ti), 2e-4), fl)


# ---- быстрый прогноз и сдвиг -----------------------------------------------------------------------------------------------------------------
def test_bystryj_prognoz_ta_zhe_data_i_mutaciya_v():
    cal = pd.bdate_range("2019-01-01", periods=5)
    df = pd.DataFrame(dict(ticker=["A", "A", "B"], date=[cal[1], cal[2], cal[1]]))
    e1 = pd.DataFrame(dict(ticker=["A"] * 5 + ["B"] * 5, date=list(cal) * 2, f=[float(i) for i in range(5)] + [10.0 + i for i in range(5)]))
    assert SS.bystryj_prognoz(df, e1).tolist() == [1.0, 2.0, 11.0]  # прогноз h1 той же даты d
    assert SS.bystryj_prognoz(df, e1, sdvig=1).tolist() == [2.0, 3.0, 12.0]  # мутация (в): с даты d + 1 — другие числа
    assert np.isnan(SS.bystryj_prognoz(pd.DataFrame(dict(ticker=["C"], date=[cal[1]])), e1)).all()  # нет строки h1 — NaN, слой строку не меняет


def test_sloj_s_sdvig_k_h1_tolko_v_stresse_i_bez_h1_ne_menyaet():
    ti, date, tp, rv, a, b, fl = stroki_s()
    F, e1 = np.exp(a), np.exp(b)
    r = SS.sloj_s(ti, date, tp, rv, F, e1, fl)
    m = fl & (r["w"] > 0)
    assert m.any() and (r["F"][~fl] == F[~fl]).all()
    np.testing.assert_allclose(np.log(r["F"][m]), (1 - r["w"][m]) * a[m] + r["w"][m] * b[m], rtol=1e-13)  # ln F = (1 − w)·ln F_h + w·ln F_h1
    assert (r["F"][m] > F[m]).all() and (r["F"][m] <= e1[m] * (1 + 1e-12)).all()
    e1n = e1.copy()
    e1n[m] = np.nan  # нет строки h1 — прогноз не меняется
    assert (SS.sloj_s(ti, date, tp, rv, F, e1n, fl)["F"][m] == F[m]).all()


# ---- С2 ----------------------------------------------------------------------------------------------------------------------------------------
def pul_sint(n=420, seed=5, stress_k=(200, 260)):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=n + 1)
    rows = []
    for i in range(17):
        for k in range(n):
            st = stress_k[0] <= k < stress_k[1] or k % 97 < 9
            f0 = 1e-4 * np.exp(rng.normal(0, 0.1))  # ряд 0 хорош в стрессе, ряд 1 вне стресса
            rv = 1e-4 * (3.0 if st else 1.0) * np.exp(rng.normal(0, 0.05))
            rows.append(dict(ticker=f"T{i:02d}", date=cal[k], tp=cal[k + 1], rv=rv, f_harj=rv * np.exp(rng.normal(0, 0.05)) if st else f0 * 0.3,
                             f_lgbm=f0 if st else rv * np.exp(rng.normal(0, 0.05)), f_xgb=f0 * 0.5, stress=st))
    df = pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True)
    return df, df["stress"].to_numpy()


def test_c2_bez_stressa_ravno_p2_i_v_stresse_luchshe():
    df, fl = pul_sint()
    cols = list(PP.BAZA)
    pul = PP.Pul(df, cols)
    p2 = pul.prognoz(pul.vesa_pravila("P2_Wexp_ur"), False)
    for f in (np.zeros(len(df), bool), np.ones(len(df), bool)):  # все строки «остальные» либо все — стресс: наборы весов равны общим
        np.testing.assert_allclose(SS.c2_prognoz(pul, f), p2, rtol=1e-6)
    c2 = SS.c2_prognoz(pul, fl)
    L = lambda f: float(np.mean((df["rv"] / f - np.log(df["rv"] / f) - 1)[fl & (df["date"] > df["date"].unique()[300])]))  # noqa: E731
    assert L(c2) < L(p2)  # свои веса стресса дают меньшую потерю на строках стресса


# ---- В2 ----------------------------------------------------------------------------------------------------------------------------------------
def spec_v2(spec):
    ti, d, tp, rv, f, y = (np.array(x) for x in zip(*spec))
    return ti.astype(int), D0 + pd.to_timedelta(d, "D"), D0 + pd.to_timedelta(tp, "D"), rv.astype(float), f.astype(float), y.astype(int)


def test_styanut_izvestnyj_otvet():
    assert V2.styanut(1.0, 3.0, 30) == pytest.approx(2.0, rel=1e-14)  # n_б = 30 — половина пути к своему
    assert V2.styanut(1.5, np.nan, 0) == 1.5  # нет строк бумаги — общий
    assert V2.styanut(1.5, 4.0, 1) == pytest.approx(1.5 + (4.0 - 1.5) / 31, rel=1e-14)


def test_v2_izvestnyj_otvet_stagivanie_k_obshchemu_i_mutaciya_g(monkeypatch):
    """Ячейка 1: бумага 0 — 10 строк rv/f = 2, бумага 1 — одна строка rv/f = 4, бумага 2 — строк нет. На дату 100 общий множитель — как в слое В: 1 + 11/41·(3 − 1)."""
    spec = [(0, k, k + 1, 2.0, 1.0, 1) for k in range(10)] + [(1, 5, 6, 4.0, 1.0, 1)] + [(0, 100, 101, 7.0, 1.0, 1), (1, 100, 101, 7.0, 1.0, 1), (2, 100, 101, 7.0, 1.0, 1)]
    m, nb, ob = V2.mnozhiteli_bumag(*spec_v2(spec))
    mo = 1 + 11 / 41 * (3.0 - 1.0)
    assert ob[-3:] == pytest.approx([mo] * 3, rel=1e-14) and nb[-3:].tolist() == [10, 1, 0]
    assert m[-3:] == pytest.approx([mo + 10 / 40 * (2.0 - mo), mo + 1 / 31 * (4.0 - mo), mo], rel=1e-14)
    monkeypatch.setattr(V2, "styanut", lambda mo_, ms, nb_, k=30: np.where(np.asarray(nb_) > 0, ms, mo_))  # мутация (г): множитель бумаги не стянут к общему
    mm = V2.mnozhiteli_bumag(*spec_v2(spec))[0]
    assert mm[-3] == pytest.approx(2.0) and abs(mm[-3] - (mo + 10 / 40 * (2.0 - mo))) > 0.1 and abs(mm[-2] - 4.0) < 1e-12  # тест выше на мутации упал бы


def test_v2_yachejka_00_bez_istorii_tolko_tp_ne_bolshe_d_i_mutaciya(monkeypatch):
    spec = [(0, 0, 1, 5.0, 1.0, 0), (0, 3, 4, 5.0, 1.0, 2), (0, 0, 20, 9.0, 1.0, 1), (0, 5, 6, 1.0, 1.0, 1)]
    m, nb, ob = V2.mnozhiteli_bumag(*spec_v2(spec))
    assert m[0] == 1.0 and m[1] == 1.0 and nb[3] == 0 and m[3] == 1.0  # (0,0) не меняется; нет известных строк; строка с tp = 20 на дату 5 не известна
    mut_b(monkeypatch)
    m2, nb2, _ = V2.mnozhiteli_bumag(*spec_v2(spec))
    assert nb2[3] > nb[3] and m2[3] > 1.2  # мутация (б) видна и в В2: попала строка с tp = 20 (и своя с tp = 6)


def test_v2_perebor_svoj_minimum_pri_k0_i_otkaz_plohih_vhodov():
    """Честная половина: при kb → 0 множитель бумаги — минимум QLIKE её собственных известных строк (перебор 4000 значений); при общем множителе ≈ 1 (k большой) — тоже."""
    rng = np.random.default_rng(4)
    ak = np.exp(rng.normal(0, 0.7, 50))
    spec = [(0, k, k + 1, float(ak[k]), 1.0, 3) for k in range(50)] + [(1, k, k + 1, 1.0, 1.0, 3) for k in range(5)] + [(0, 200, 201, 1.0, 1.0, 3)]
    ti, d, tp, rv, f, y = spec_v2(spec)
    m = V2.mnozhiteli_bumag(ti, d, tp, rv, f, y, kb=1e-12)[0][-1]
    obj = lambda c: float(np.sum(ak / c + np.log(c)))  # noqa: E731
    assert obj(m) <= min(obj(c) for c in np.exp(np.linspace(-3, 3, 4000))) + 1e-12 and m == pytest.approx(float(ak.mean()), rel=1e-9)
    for i, bad in ((3, 0.0), (3, np.nan), (4, 0.0)):
        x = list(spec_v2(spec[:3]))
        x[i] = x[i].copy()
        x[i][0] = bad
        with pytest.raises(ValueError):
            V2.mnozhiteli_bumag(*x)


def test_v2_dyra_u_bumagi_i_pustaya_lenta():
    spec = [(0, 0, 1, 2.0, 1.0, 1), (1, 40, 41, 2.0, 1.0, 1), (0, 50, 51, 1.0, 1.0, 1)]  # у бумаги 1 нет строк до даты 40
    m, nb, ob = V2.mnozhiteli_bumag(*spec_v2(spec))
    assert nb[1] == 0 and m[1] == ob[1]
    e = V2.mnozhiteli_bumag(*(x[:0] for x in spec_v2(spec)))
    assert len(e[0]) == 0


def test_sloj_v2_sovpadaet_s_v_kogda_bumaga_edinstvennaya():
    """Одна бумага: общий множитель и множитель бумаги — те же строки; m_свое = m_общ без стягивания → m_бумаги − m_общ = n/(n+30)·(m_своё − m_общ), где m_общ = 1 + n/(n+30)(m_своё − 1)."""
    spec = [(0, k, k + 1, 2.0, 1.0, 1) for k in range(20)] + [(0, 100, 101, 1.0, 1.0, 1)]
    m, nb, ob = V2.mnozhiteli_bumag(*spec_v2(spec))
    mo = 1 + 20 / 50 * (2.0 - 1.0)
    assert ob[-1] == pytest.approx(mo, rel=1e-14) and m[-1] == pytest.approx(mo + 20 / 50 * (2.0 - mo), rel=1e-14) and V.K_STYAG == V2.K_STYAG_B == 30
    assert G.VARIANTY[-1] == "G3_k2" and "G4" in G.VARIANTY
