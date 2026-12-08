"""Круг 2, лист К (Z05, К03): правила C1–C4 и C-мета — известные ответы, независимый пересчёт, утечка и мутации. Сети нет; настоящие ряды — панели `panel_r`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from models_v2.gl3v.gibrid import krug2_kalibr as K, metr, pravila_c as C, smes
from tests.gl3v_gibrid.test_smes import sint

KOMP3 = ["f_harj", "f_lgbm", "f_xgb"]
DATY = ("2017-09-04", "2017-12-15")


def sint_c(n=320, h=3, seed=0, f_of=None, tickers=("A", "B", "C")) -> pd.DataFrame:
    """Строки круга 2 на синтетике: ряды `sint` плюс признаки состояния (дата — случайные, цель — день недели)."""
    df = sint(n=n, tickers=tickers, h=h, seed=seed, f_of=f_of)
    rng = np.random.default_rng(seed + 1)
    D = np.sort(df["date"].unique())
    rynok = dict(zip(D, rng.normal(0, 1, len(D))))
    df["s_ur22"], df["s_ur252"] = rng.normal(0, 1, len(df)), rng.normal(0, 1, len(df))
    df["s_rynok_otkl"] = df["date"].map(rynok)
    df["s_skachok_flag"] = rng.integers(0, 2, len(df)).astype(float)
    df["vyh_d"] = (df["date"].dt.dayofweek == 0).astype(float)
    df["vyh_tp"] = (df["tp"].dt.dayofweek == 4).astype(float)
    df["s_razbros"] = np.log(df[KOMP3]).std(axis=1, ddof=1)
    return df[list(C.KOLONKI)]


def otnoshenie(df):
    return df["rv"] / np.exp(np.log(df[KOMP3]).mean(axis=1))


def stroka(it, name, t, d) -> float:
    R = it.R
    return float(it.M[name][np.flatnonzero((R.df["ticker"] == t) & (R.df["date"] == d))[0]])


def ref_c1(df, d, t, W, usech):
    r = otnoshenie(df)
    g = df[(df["ticker"] == t) & (df["tp"] <= d)].sort_values("date")
    x = r[g.index].to_numpy()
    x = x if W is None else x[-W:]
    x = np.minimum(x, 10.0) if usech else x
    return 1.0 + len(x) / (len(x) + 50.0) * (x.mean() - 1.0) if len(x) else 1.0


def ref_c2(df, d, t):
    """Независимый пересчёт C2: границы — по известным строкам первого дня месяца, ячейка строки, среднее rv/f по известным строкам ячейки."""
    r, D = otnoshenie(df), np.sort(df["date"].unique())
    ym = pd.DatetimeIndex(D).to_period("M")
    j0 = D[np.flatnonzero(ym == pd.Timestamp(d).to_period("M"))[0]]
    x = df.loc[df["tp"] <= j0, "s_rynok_otkl"].dropna()
    if len(x) == 0:
        return 1.0
    q1, q2 = np.quantile(x, [1 / 3, 2 / 3])

    def cell(z):
        return z["vyh_tp"] * 6 + ((z["s_rynok_otkl"] > q1).astype(int) + (z["s_rynok_otkl"] > q2)) * 2 + z["s_skachok_flag"]
    kn = df[df["tp"] <= d]
    cr = cell(df[(df["ticker"] == t) & (df["date"] == d)]).iloc[0]
    v = r[kn.index[cell(kn) == cr]]
    return 1.0 + len(v) / (len(v) + 200.0) * (v.mean() - 1.0) if len(v) else 1.0


def test_styagivanie_izvestnyj_otvet():
    assert C.styagivanie(2.0, 50, 50.0) == 1.5
    assert C.styagivanie(2.0, 150, 50.0) == 1.75
    assert C.styagivanie(np.nan, 0, 50.0) == 1.0
    assert C.styagivanie(0.5, 50, 50.0) == 0.75  # множитель < 1 тянется к 1 снизу


def test_c1_izvestnyj_otvet_postoyannoe_otnoshenie_i_usechenie(monkeypatch):
    df = sint_c(n=200, f_of=lambda rng, lv, rv: [rv / 2.0] * 3)  # rv/f = 2 везде
    it = C.schitat(df)
    R = it.R
    j = 150
    for t in range(R.nt):
        n = min(66, int(R.k[j, t]))
        assert np.isclose(it.tab["c1"]["C1_W66_prost"][0][j, t], 1 + n / (n + 50.0))
    d20 = sint_c(n=200, f_of=lambda rng, lv, rv: [rv / 20.0] * 3)  # rv/f = 20: усечение даёт 10
    i2 = C.schitat(d20)
    n = min(66, int(i2.R.k[150, 0]))
    assert np.isclose(i2.tab["c1"]["C1_W66_prost"][0][150, 0], 1 + n / (n + 50.0) * 19.0)
    assert np.isclose(i2.tab["c1"]["C1_W66_usech"][0][150, 0], 1 + n / (n + 50.0) * 9.0)
    monkeypatch.setattr(C, "styagivanie", lambda m, n, k: 1.0 - n / (n + k) * (m - 1.0))  # мутация: перепутанный знак
    mut = C.schitat(df)
    assert not np.isclose(mut.tab["c1"]["C1_W66_prost"][0][j, 0], 1 + min(66, int(R.k[j, 0])) / (min(66, int(R.k[j, 0])) + 50.0))


def test_c1_c2_protiv_nezavisimogo_perescheta():
    df = sint_c(n=300)
    it = C.schitat(df)
    D = it.R.D
    for j in (30, 140, 230, 299):
        d = pd.Timestamp(D[j])
        for t in ("A", "C"):
            for name, W, us in (("C1_W66_prost", 66, False), ("C1_W252_usech", 252, True), ("C1_Wexp_prost", None, False)):
                assert np.isclose(stroka(it, name, t, d), ref_c1(df, D[j], t, W, us), rtol=1e-12), (name, j, t)
            assert np.isclose(stroka(it, "C2", t, d), ref_c2(df, D[j], t), rtol=1e-12), ("C2", j, t)


def test_c2_izvestnyj_otvet_dve_yachejki():
    """Выходной день цели: rv/f = 3; остальные строки: rv/f = 0.5; множитель ячейки — стянутое среднее известных строк этой ячейки."""
    df = sint_c(n=300, f_of=lambda rng, lv, rv: [rv] * 3)
    df["rv"] = df["rv"] * np.where(df["vyh_tp"] == 1, 3.0, 0.5)  # f = старый rv (тройка одинаковых) → r = 3 или 0.5
    it = C.schitat(df)
    j = 280
    d = pd.Timestamp(it.R.D[j])
    for t in ("A", "B"):
        kn = df[(df["tp"] <= it.R.D[j])]
        v = df[(df["ticker"] == t) & (df["date"] == d)].iloc[0]
        r = otnoshenie(df)
        c = r[kn.index[(kn["vyh_tp"] == v["vyh_tp"]) & (kn["s_skachok_flag"] == v["s_skachok_flag"])]]
        # в ячейке (выходной × треть × флаг) все r одинаковы (3 или 0.5): стянутое среднее — функция числа строк ячейки
        assert np.allclose(c, 3.0 if v["vyh_tp"] == 1 else 0.5)
        assert stroka(it, "C2", t, d) > 1.0 if v["vyh_tp"] == 1 else stroka(it, "C2", t, d) < 1.0


def test_c3_minimum_izvestnyj_otvet_i_perebor():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(4000, 3))
    b0, beta = C.minimum_c3(Z, np.exp(0.2 + 0.7 * Z[:, 0] - 0.4 * Z[:, 2]))  # r = exp(η) без шума: минимум в η = ln r
    assert abs(b0 - 0.2) < 2e-3 and np.allclose(beta, [0.7, 0.0, -0.4], atol=2e-3)
    r = np.exp(0.1 + 0.3 * Z[:, 1] + rng.normal(0, 0.5, len(Z)))
    b0, beta = C.minimum_c3(Z, r)
    A = np.column_stack([np.ones(len(Z)), Z])
    eta = lambda b: np.einsum("ij,j->i", A, b)  # noqa: E731  (не matmul: на macOS BLAS даёт ложные предупреждения)
    obj = lambda b: float((r * np.exp(-eta(b)) + eta(b)).sum() + (b[1:] ** 2).sum())  # noqa: E731
    ref = optimize.minimize(obj, np.zeros(4), method="BFGS", options=dict(gtol=1e-9)).x
    assert np.allclose(np.r_[b0, beta], ref, atol=1e-5)
    assert obj(np.r_[b0, beta]) <= obj(ref) + 1e-8


def test_c3_koefficienty_postoyanny_vnutri_goda_i_do_126_dat_edinica():
    df = sint_c(n=620)
    it = C.schitat(df)
    R, X = it.R, it.R.df[list(C.PRIZNAKI_C3)].to_numpy(float)
    god = pd.DatetimeIndex(R.D).year.to_numpy()[R.dj]
    m = it.M["C3"]
    assert (m[R.nk[R.dj] < 126][god[R.nk[R.dj] < 126] == 2017] == 1.0).all() and (m[god == 2017] == 1.0).all()
    for y in (2018, 2019):
        s = god == y
        A = np.column_stack([np.ones(s.sum()), X[s]])
        c, *_ = np.linalg.lstsq(A, np.log(m[s]), rcond=None)
        assert np.abs(np.einsum("ij,j->i", A, c) - np.log(m[s])).max() < 1e-9  # ln m линейна по признакам с одними коэффициентами на год
    assert np.abs(np.log(m[god == 2018])).max() > 0.0


def test_c4_granicy_protiv_perebora_i_primenenie():
    df = sint_c(n=400)
    R = smes.Ryad(df)
    for W in (20, 252):
        lo, hi = C.granicy_c4(R, W)
        for j in (3, 100, 399):
            for i, t in enumerate(R.tickers):
                g = df[(df["ticker"] == t) & (df["tp"] <= R.D[j])].sort_values("date").tail(W)["rv"]
                if len(g):
                    assert lo[j, i] == g.min() and hi[j, i] == g.max()
                else:
                    assert np.isnan(lo[j, i]) and np.isnan(hi[j, i])
    f = np.array([100.0, 0.001, 5.0, 5.0])
    lo, hi = np.array([1.0, 1.0, 2.0, np.nan]), np.array([10.0, 10.0, 8.0, np.nan])
    assert np.allclose(C.primenit_c4(f, lo, hi, 1.0, 1.0), [10.0, 1.0, 5.0, 5.0])
    assert np.allclose(C.primenit_c4(f, lo, hi, 0.5, 2.0), [20.0, 0.5, 5.0, 5.0])


def test_meta_do_126_dat_A2_vnutri_mesyaca_postoyanna_i_minimum_proshlogo():
    it = C.schitat(sint_c(n=320))
    R = it.R
    for m0 in np.unique(R.m0):
        assert len(set(it.vybor[R.m0 == m0])) == 1
    assert set(it.vybor[R.nk < 126]) == {0} and it.imena[0] == "A2"
    L = metr.qlike(it.F, R.rv[:, None])
    for j0, s in it.sel.items():
        if R.nk[j0] < 126:
            continue
        kn = R.tp <= R.D[j0]
        m = pd.DataFrame(L[kn]).groupby(R.ti[kn]).mean().mean(axis=0).to_numpy()
        assert s == int(np.argmin(m)) and np.isclose(it.m17[j0], m.min())


def test_chislo_variantov_27_i_nazvaniya():
    it = C.schitat(sint_c(n=200))
    assert len(it.imena) == 27 and len(set(it.imena)) == 27 and it.imena[0] == "A2"
    assert [x for x in it.imena if "_C4_" not in x] == list(it.M)
    assert K.semejstvo("C1_W66_usech_C4_0.5_2") == ("C1", "0.5_2") and K.semejstvo("A2_C4_1_1") == ("C4", "1_1") and K.semejstvo("C3") == ("C3", "net")


def proverit_net_utechki(df, daty=DATY):
    u = C.proverka_utechki(df, daty)
    assert u == {"mnozh": 0.0, "prognoz": 0.0, "meta": 0}, u


def test_net_utechki_sintetika():
    proverit_net_utechki(sint_c(n=320))


def test_mutaciya_tp_bolshe_d_v_okno_lovitsya(monkeypatch):
    df = sint_c(n=320)
    monkeypatch.setattr(smes, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, d + np.timedelta64(10, "D"), side="right"))
    with pytest.raises(AssertionError):
        proverit_net_utechki(df)


def test_mutaciya_tp_bolshe_d_tolko_v_c2_c3_lovitsya(monkeypatch):
    df = sint_c(n=320)
    orig = C.poryadok_tp

    def utechka(R):
        order, cnt = orig(R)
        return order, np.minimum(cnt + 40, len(order))
    monkeypatch.setattr(C, "poryadok_tp", utechka)
    u = C.proverka_utechki(df, DATY)
    assert u["mnozh"] > 0 and u["prognoz"] > 0


def test_mutaciya_granicy_tretej_po_vsem_strokam_lovitsya(monkeypatch):
    """Границы третей s_rynok_otkl по всем строкам, а не по известным: от rv не зависят — ловит подмена признаков со строк date > d."""
    df = sint_c(n=320)
    monkeypatch.setattr(C, "vyborka_granic", lambda rynok, order, nj: rynok)
    u = C.proverka_utechki(df, DATY)
    assert u["mnozh"] > 0 and u["prognoz"] > 0


def test_mutaciya_granicy_c4_s_budushchim_lovitsya(monkeypatch):
    df = sint_c(n=320, f_of=lambda rng, lv, rv: [lv * float(np.exp(rng.normal(0, 1.5))) for _ in range(3)])  # прогнозы часто вне границ
    proverit_net_utechki(df)
    orig = C.granicy_c4

    def utechka(R, W=C.OKNO_C4):
        lo, hi = orig(R, W)
        return np.roll(lo, -20, axis=0), np.roll(hi, -20, axis=0)  # граница с даты на 20 дат вперёд
    monkeypatch.setattr(C, "granicy_c4", utechka)
    u = C.proverka_utechki(df, DATY)
    assert u["prognoz"] > 0


panel_est = K.fajl_r("full", 22).exists() and K.fajl_r("T2019", 22).exists()
real = pytest.mark.skipif(not panel_est, reason="панели panel_r отсутствуют в этой копии")


@real
def test_real_net_utechki_dve_daty_h22():
    df_f, _ = K.vhod(22)
    proverit_net_utechki(df_f, ["2018-07-02", "2021-03-15"])


@real
def test_real_ohrana_dat_i_tp_monotonen_po_bumage():
    for h in (1, 22):
        df_f, df_t = K.vhod(h)
        for d in (df_f, df_t):
            assert d["tp"].max() <= pd.Timestamp("2026-02-27") and d["date"].max() <= pd.Timestamp("2025-12-31")
            assert all(g["tp"].is_monotonic_increasing for _, g in d.sort_values("date").groupby("ticker"))


@real
def test_real_osnova_i_komponenty_ravny_krugu_1_i_ryad_meta_sovpadaet():
    R = K.schitat_gorizont(22)
    tab = {"REZ": pd.DataFrame(R["rez"])}
    assert K.sverka_krug1(tab, pd.DataFrame(R["komp"])) < 1e-9
    r = tab["REZ"]
    assert len(r) == 84 and r["variant"].nunique() == 28 and set(r["period"]) == {"full", "full_bez2022", "T2019"}
    s = R["ryady"][f"C_meta_full_h22"]
    assert list(s.columns) == ["ticker", "date", "tp", "f", "rv", "loss"]
    assert np.allclose(s["loss"], metr.qlike(s["f"], s["rv"]))
    m = float(s.groupby("ticker")["loss"].mean().mean())  # независимо от metr.m17
    assert abs(m - r[(r["variant"] == "C_meta") & (r["period"] == "full")]["m17"].iloc[0]) < 1e-12


@real
def test_real_vyhodnye_chislo_strok_i_ostalnye():
    R = K.schitat_gorizont(5)
    v = R["vyh"]
    df_f, _ = K.vhod(5)
    n = int((df_f["vyh_tp"] == 1).sum())
    a = v[(v["variant"] == "A2") & (v["podvyborka"] == "vyhodnoj")]
    assert a["n_strok"].sum() == n > 0 and list(a["god"]) == [2025]
    assert (v[v["podvyborka"] == "vyhodnoj"].groupby("variant")["n_strok"].first() == n).all()
