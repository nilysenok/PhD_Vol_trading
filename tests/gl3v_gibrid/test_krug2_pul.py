"""Лист П круга 2 (К02, пул): известные ответы, независимый пересчёт, перебор, утечка (синтетика и настоящие ряды) и мутации. Сети нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug2_pul as K, krug2_pul_tabl as T, metr, pravila_p as PP, smes
from models_v2.gl3v.gibrid.pravila_p import Pul
from tests.gl3v_gibrid.test_pravila_a import panel17

EXTRA = ("f_a", "f_b", "f_c")
COLS = list(PP.BAZA) + list(EXTRA)
SIGMY = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8)


def sint(n=320, tickers=("A", "B", "C"), seed=0, f_of=None, h=3) -> pd.DataFrame:
    """Строки (ticker, date, tp, rv, 6 прогнозов пула); f_of(rng, lv, rv) → шесть прогнозов (по умолчанию — шум разной силы вокруг уровня)."""
    rng = np.random.default_rng(seed)
    E = pd.bdate_range("2017-01-02", periods=n + h)
    rows = []
    for t in tickers:
        for i in range(n):
            lv = float(np.exp(rng.normal(-8, 0.3)))
            rv = lv * float(np.exp(rng.normal(0, 0.4)))
            f = f_of(rng, lv, rv) if f_of else [lv * float(np.exp(s * rng.normal())) for s in SIGMY]
            rows.append(dict(ticker=t, date=E[i], tp=E[i + h], rv=rv, **dict(zip(COLS, f))))
    return pd.DataFrame(rows)


def qlike_ref(f, rv):
    r = np.asarray(rv) / np.asarray(f)
    return r - np.log(r) - 1.0


def obj_ref(df, cols, d, W, log, w):
    """Независимый QLIKE смеси w: строки tp ≤ d, последние W строк бумаги (None — все), среднее по бумагам их средних."""
    out = []
    for _, g in df[df["tp"] <= d].groupby("ticker"):
        g = g.sort_values("date")
        g = g.tail(W) if W else g
        X = g[cols].to_numpy(float)
        f = np.exp(np.einsum("ij,j->i", np.log(X), w)) if log else np.einsum("ij,j->i", X, w)
        out.append(qlike_ref(f, g["rv"].to_numpy()).mean())
    return float(np.mean(out))


def proverit_p2_protiv_perebora(P, df, j0, W, log, n=3000):
    """Оптимум движка на независимо выбранных строках не хуже вершин, середин рёбер, случайных точек и их окрестности (честная половина — перебор)."""
    w = P.ves_p2(j0, W, log)
    K = len(P.cols)
    rng = np.random.default_rng(1)
    cand = list(np.eye(K)) + list(rng.dirichlet(np.ones(K) * 0.5, n))
    cand += [(np.eye(K)[i] + np.eye(K)[j]) / 2 for i in range(K) for j in range(i + 1, K)]
    for _ in range(n):
        v = np.clip(w + 0.05 * rng.normal(size=K), 0, None)
        cand.append(v / v.sum())
    d = P.R.D[j0]
    mine = obj_ref(df, P.cols, d, W, log, w)
    best = min(obj_ref(df, P.cols, d, W, log, c) for c in cand)
    assert mine <= best + 1e-10, (W, log, mine, best)
    assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all()


def indeks_mesyaca(P, nomer=-1):
    return int(P.nach[nomer])


def test_sostav_kartochki():
    s1, s5, s22 = PP.sostav(1), PP.sostav(5), PP.sostav(22)
    assert len(s1) == 10 and len(s5) == 15 and len(s22) == 20
    assert s1[:3] == ["f_harj", "f_lgbm", "f_xgb"] and "f_harc" not in s1 and "f_lgbm_bs" not in s1
    assert "f_harc" in s5 and "f_lgbm_bs" not in s5 and [c for c in s5 if c.startswith("f_h1_")] == [f"f_h1_{x}" for x in ("harj", "lgbm", "xgb", "xgb_opora")]
    assert {"f_harc", "f_lgbm_bs"} <= set(s22) and sum(c.startswith("f_h5_") for c in s22) == 4 and sum(c.startswith("f_h1_") for c in s22) == 4
    assert all(len(set(s)) == len(s) for s in (s1, s5, s22))
    assert PP.IMENA == ["A2", "P1", "P2_W504_ur", "P2_W504_log", "P2_Wexp_ur", "P2_Wexp_log", "P4_k3", "P4_k5"]


def test_P1_izvestnyj_otvet_geometricheskoe_srednee():
    """Отношения f/rv = (2, 0.5, 1, 1, 1, 1): геометрическое среднее равно 1 → P1 = rv, потеря 0."""
    c = (2.0, 0.5, 1.0, 1.0, 1.0, 1.0)
    df = sint(f_of=lambda rng, lv, rv: [rv * x for x in c])
    it = Pul(df, COLS).schitat()
    assert np.allclose(it.F[:, PP.IMENA.index("P1")], it.P.rv, rtol=1e-12)
    assert np.abs(metr.qlike(it.F[:, PP.IMENA.index("P1")], it.P.rv)).max() < 1e-12


def proverit_p2_tochnyj_ryad(df):
    """Компонента f_a = rv: минимум QLIKE — вершина (вес 1 на f_a) во всех четырёх вариантах P2; прогноз после 126 дат = rv."""
    P = Pul(df, COLS)
    j0 = indeks_mesyaca(P)
    for W in (504, None):
        for log in (False, True):
            w = P.ves_p2(j0, W, log)
            assert w[COLS.index("f_a")] > 0.999, (W, log, np.round(w, 3))
    it = P.schitat()
    ok = P.R.nk[P.R.m0[P.R.dj]] >= 126
    assert np.allclose(it.F[ok, PP.IMENA.index("P2_Wexp_ur")], P.rv[ok], rtol=1e-3)


def f_tochnyj(rng, lv, rv):
    return [lv * float(np.exp(s * rng.normal())) for s in SIGMY[:3]] + [rv, lv * float(np.exp(0.5 * rng.normal())), lv * float(np.exp(0.7 * rng.normal()))]


def test_P2_izvestnyj_otvet_tochnyj_ryad():
    proverit_p2_tochnyj_ryad(sint(f_of=f_tochnyj))


def test_mutaciya_znak_minimuma_P2(monkeypatch):
    """(в) минимум QLIKE заменён максимумом (перепутанный знак): известный ответ обязан упасть."""
    orig = PP.minimize

    def maks(fg, w0, **kw):
        return orig(lambda w: tuple(-x for x in fg(w)), w0, **kw)

    monkeypatch.setattr(PP, "minimize", maks)
    with pytest.raises(AssertionError):
        proverit_p2_tochnyj_ryad(sint(f_of=f_tochnyj))


def test_P2_potolok_nol_na_vnutrennem_optimume():
    """f = (0.5, 2, 100)·rv и т. п.: смесь с f = rv существует (уровни: 0.5a + 2b = 1), QLIKE = 0 — нижняя граница, движок её достигает."""
    df = sint(f_of=lambda rng, lv, rv: [0.5 * rv, 2 * rv, 100 * rv, 100 * rv, 100 * rv, 100 * rv])
    P = Pul(df, COLS)
    j0 = indeks_mesyaca(P)
    for log in (False, True):
        w = P.ves_p2(j0, None, log)
        f = np.exp(np.einsum("ij,j->i", P.LX, w)) if log else np.einsum("ij,j->i", P.X, w)
        assert np.abs(metr.qlike(f, P.rv)).max() < 1e-6, (log, np.round(w, 3))


@pytest.mark.parametrize("W,log", [(504, False), (504, True), (None, False), (None, True)])
def test_P2_ne_huzhe_perebora_i_nezavisimye_stroki(W, log):
    df = sint(n=300, seed=3)
    P = Pul(df, COLS)
    proverit_p2_protiv_perebora(P, df, indeks_mesyaca(P), W, log)


def df_smena_rezhima():
    """Первые 100 строк каждой бумаги точен f_a, остальные 700 — f_b; к строке 800 окно 504 видит только f_b."""
    df = sint(n=800, tickers=("A", "B"), f_of=lambda rng, lv, rv: [lv * 3] * 3 + [rv, lv * 3, lv * 3], seed=5)
    n = df.groupby("ticker").cumcount().to_numpy()
    df["f_a"] = np.where(n < 100, df["rv"], df["rv"] * 3.0)
    df["f_b"] = np.where(n < 100, df["rv"] * 3.0, df["rv"])
    return df


def proverit_okno_504():
    df = df_smena_rezhima()
    P = Pul(df, COLS)
    j0 = int(P.nach[-1])
    assert P.R.k[j0].min() > 600
    for log in (False, True):
        w4, we = P.ves_p2(j0, 504, log), P.ves_p2(j0, None, log)
        assert w4[COLS.index("f_b")] > 0.999 and we[COLS.index("f_a")] > 0.005, (log, np.round(w4, 3), np.round(we, 3))
        proverit_p2_protiv_perebora(P, df, j0, 504, log, n=500)


def test_P2_okno_504_beret_poslednie_izvestnye_stroki():
    proverit_okno_504()


def test_mutaciya_g_okno_W_ne_primenyaetsya(monkeypatch):
    """(г) окно W игнорируется (все известные строки): проверка окна обязана упасть."""
    orig = Pul.stroki
    monkeypatch.setattr(Pul, "stroki", lambda self, j, W: orig(self, j, None))
    with pytest.raises(AssertionError):
        proverit_okno_504()


def ref_vybor_p4(df, cols, d, k):
    """Независимо: k рядов с наименьшим М17 на строках tp ≤ d (среднее по бумагам среднего по бумаге)."""
    kn = df[df["tp"] <= d]
    m = np.array([np.mean([qlike_ref(g[c], g["rv"]).mean() for _, g in kn.groupby("ticker")]) for c in cols])
    return set(np.argsort(m, kind="stable")[:k])


def proverit_p4(df=None):
    df = sint(n=300, seed=4) if df is None else df
    P = Pul(df, COLS)
    for j0 in P.nach[-3:]:
        j0 = int(j0)
        for k in PP.K_P4:
            w = P.ves_p4(j0, k)
            assert set(np.flatnonzero(w)) == ref_vybor_p4(P.df, COLS, P.R.D[j0], k), (j0, k)
            assert np.isclose(w.sum(), 1.0) and np.allclose(w[w > 0], 1.0 / k)
    return P


def test_P4_k_luchshih_po_proshlomu_M17_nezavisimyj_etalon():
    P = proverit_p4()
    for k in PP.K_P4:  # ряд с наименьшим шумом (f_harj, σ = 0.2) обязан входить в оба набора
        assert 0 in np.flatnonzero(P.ves_p4(int(P.nach[-1]), k))


def test_mutaciya_P4_berut_hudshih(monkeypatch):
    """(д) P4 берёт k рядов с наибольшим прошлым М17: проверка набора обязана упасть."""
    def hudshie(self, j0, k):
        sredn, chislo = self.R.okno_srednie(self.cs, [j0], None)
        m = smes.po_bumagam(sredn, chislo)[0]
        w = np.zeros(len(self.cols))
        w[np.argsort(-m, kind="stable")[:k]] = 1.0 / k
        return w

    monkeypatch.setattr(Pul, "ves_p4", hudshie)
    with pytest.raises(AssertionError):
        proverit_p4()


def test_do_126_dat_vse_pravila_ravny_P1_i_meta_P1():
    df = sint(n=300, seed=6)
    it = Pul(df, COLS).schitat()
    R = it.P.R
    ran = R.nk[R.m0[R.dj]] < PP.MIN_ISTORIYA
    assert ran.any() and (~ran).any()
    P1 = it.F[:, PP.IMENA.index("P1")]
    for p in PP.IMENA[2:]:
        assert np.allclose(it.F[ran, PP.IMENA.index(p)], P1[ran], rtol=1e-12), p
    assert np.allclose(it.f_meta[ran], P1[ran], rtol=1e-12)
    assert (it.vybor[R.nk[R.m0] < PP.MIN_ISTORIYA] == PP.IMENA.index("P1")).all()


def test_meta_nezavisimyj_argmin_proshlogo_M17_i_postoyanna_v_mesyace():
    df = sint(n=320, seed=7)
    it = Pul(df, COLS).schitat()
    P, R = it.P, it.P.R
    for m0 in np.unique(R.m0):
        assert len(set(it.vybor[R.m0 == m0])) == 1
    L = metr.qlike(it.F, P.rv[:, None])
    for j0 in P.nach:
        j0 = int(j0)
        if R.nk[j0] < PP.MIN_ISTORIYA:
            continue
        kn = (P.df["tp"] <= R.D[j0]).to_numpy()
        m = [pd.Series(L[kn, q]).groupby(P.df.loc[kn, "ticker"].to_numpy()).mean().mean() for q in range(L.shape[1])]
        assert it.vybor[j0] == int(np.argmin(m)), j0
    assert len(set(it.vybor)) > 1  # мета в самом деле переключается на этой синтетике


def test_vesa_neotricatelnye_summa_edinitsa():
    it = Pul(sint(n=300, seed=8), COLS).schitat()
    for p, ws in it.vesa.items():
        for w in ws.values():
            assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all(), p


def proverit_net_utechki(df, cols=COLS, daty=("2017-09-04", "2017-12-15")):
    r = PP.proverka_utechki(df, cols, daty)
    assert r == {"vesa": 0.0, "prognoz": 0.0, "meta": 0}, r


def test_prognoz_na_datu_d_ne_menyaetsya_pri_podmene_rv_s_tp_bolshe_d_sintetika():
    """Обязательный тест: подмена всех rv со строк tp > d не меняет веса P2/P4 до d, прогнозы всех кандидатов и P-меты, выбор меты."""
    proverit_net_utechki(sint(n=320, seed=9))


def test_podmena_rv_menyaet_vesa_posle_d_kontrol_testa():
    df = sint(n=320, seed=9)
    a = Pul(df, COLS).schitat()
    d2 = df.copy()
    m = d2["tp"] > pd.Timestamp("2017-09-04")
    d2.loc[m, "rv"] = d2.loc[m, "rv"] * 3.7 + 0.01
    b = Pul(d2, COLS).schitat()
    j = max(a.vesa["P2_Wexp_ur"])
    assert np.abs(a.vesa["P2_Wexp_ur"][j] - b.vesa["P2_Wexp_ur"][j]).max() > 1e-3


def real_h22(do="2019-06-30"):
    full, _ = K.chitat(22)
    df, cols = K.dannye(22, full, None, "full")
    return df[df["date"] <= do].reset_index(drop=True), cols


def test_prognoz_ne_menyaetsya_pri_podmene_rv_s_tp_bolshe_d_nastoyashchie_ryady():
    """Настоящие ряды h22 (пул 20 компонент, 2017 – июнь 2019), две даты: веса, прогнозы и выбор меты не меняются."""
    df, cols = real_h22()
    assert len(cols) == 20
    proverit_net_utechki(df, cols, ("2018-07-02", "2019-03-15"))


def test_mutaciya_a_v_okno_popala_stroka_tp_bolshe_d(monkeypatch):
    """(а) «известно» с запасом в 10 дней: тест утечки обязан упасть — на синтетике и на настоящих рядах."""
    monkeypatch.setattr(smes, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, d + np.timedelta64(10, "D"), side="right"))
    with pytest.raises(AssertionError):
        proverit_net_utechki(sint(n=320, seed=9))
    df, cols = real_h22("2018-12-31")
    with pytest.raises(AssertionError):
        proverit_net_utechki(df, cols, ("2018-07-02",))


def test_dyra_v_ryade_bumaga_bez_strok_i_utechki_net():
    df = sint(n=320, seed=10)
    df = df[~((df["ticker"] == "B") & (df["date"] >= pd.Timestamp("2017-05-01")) & (df["date"] <= pd.Timestamp("2017-06-15")))]
    P = Pul(df, COLS)
    for j in (60, 180, 300):
        for i, t in enumerate(P.R.tickers):
            assert P.R.k[j, i] == ((P.df["ticker"] == t) & (P.df["tp"] <= P.R.D[j])).sum()
    proverit_net_utechki(df)


def test_plohie_vhody_otkaz_a_ne_podmena():
    df = sint(n=150, seed=11)
    with pytest.raises(ValueError):
        Pul(df.iloc[0:0], COLS)  # пустая лента
    with pytest.raises(ValueError):
        Pul(df.assign(rv=np.where(df.index == 5, 0.0, df["rv"])), COLS)  # нулевой rv
    with pytest.raises(ValueError):
        Pul(df.assign(rv=np.where(df.index == 5, -1e-4, df["rv"])), COLS)  # перепутанный знак
    with pytest.raises(ValueError):
        Pul(df.assign(f_a=np.where(df.index == 7, np.nan, df["f_a"])), COLS)  # дыра в прогнозе пула
    with pytest.raises(ValueError):
        Pul(df.assign(f_b=np.where(df.index == 7, 0.0, df["f_b"])), COLS)
    with pytest.raises(ValueError):
        Pul(pd.concat([df, df.iloc[:1]]), COLS)  # повтор (ticker, date)


def test_bez_odnoj_dubl_ne_menyaet_tochnyj_ryad_menyaet():
    """Дубль компоненты (f_c = f_b): без дубля прогноз P2 тот же; точный ряд f_a = rv: без него потеря вырастает."""
    def f_of(rng, lv, rv):
        b = lv * float(np.exp(0.4 * rng.normal()))
        return [lv * float(np.exp(s * rng.normal())) for s in SIGMY[:3]] + [rv * float(np.exp(0.05 * rng.normal())), b, b]

    df = sint(n=320, seed=12, f_of=f_of)
    P = Pul(df, COLS)
    pol = P.prognoz(P.vesa_pravila("P2_Wexp_ur"), False)
    L = lambda f: metr.qlike(f, P.rv)[P.R.nk[P.R.m0[P.R.dj]] >= 126].mean()
    assert abs(L(P.p2_bez("f_c")) - L(pol)) < 1e-6
    assert L(P.p2_bez("f_a")) > L(pol) + 0.01
    with pytest.raises(ValueError):
        P.p2_bez("f_net_takoj")


def test_vklad_dat_summa_ravna_M17_i_poryadok():
    P = panel17(lambda rng, i, rv: [rv * float(np.exp(rng.normal(0, s))) for s in (0.3, 0.4, 0.5)], n=130)
    v = T.vklad_dat(P, "f_A2", n=10**6)
    assert np.isclose(v["vklad"].sum(), metr.m17(P, "f_A2", (2020, 2020)), rtol=1e-12) and np.isclose(v["dolya"].sum(), 1.0)
    assert (np.diff(v["vklad"].to_numpy()) <= 0).all() and len(T.vklad_dat(P, "f_A2")) == 30
    Q = P.copy()
    Q.loc[Q["date"] == Q["date"].unique()[50], "rv"] *= 50  # один день с выбросом rv — вклад даты №1
    assert T.vklad_dat(Q, "f_A2").iloc[0]["data"] == str(Q["date"].unique()[50])[:10]


def test_dannye_T2019_bez_komponent_bez_ryada_i_istoriya_full():
    cols = PP.sostav(5)
    n = 120
    full = pd.DataFrame({"ticker": np.repeat(["A", "B", "C"], n), "rv": 1e-3, "v_m17": True})
    full["date"] = pd.Timestamp("2018-06-01") + pd.to_timedelta(np.tile(np.arange(n), 3), unit="D")
    full["tp"] = full["date"] + pd.Timedelta(days=1)
    for c in cols:
        full[c] = 1e-3
    t19 = full.assign(date=full["date"] + pd.Timedelta(days=365), tp=full["tp"] + pd.Timedelta(days=365), f_gru=np.nan)
    df, c2 = K.dannye(5, full, t19, "T2019")
    assert "f_gru" not in c2 and len(c2) == len(cols) - 1
    assert (df["date"].dt.year <= 2018).sum() == len(full) and (df["date"].dt.year == 2019).sum() == len(t19)
    t19["f_lgbm"] = np.nan
    with pytest.raises(ValueError):
        K.dannye(5, full, t19, "T2019")


def test_otkrytiya_prodolzhayut_schet_kruga_1_a2_ne_dubliruetsya():
    k1pop = pd.DataFrame(dict(krug=1, pravilo=["A2", "A2", "A1"], period=["full", "T2019", "full"]))
    k1otk = pd.DataFrame(dict(krug=[1], nakop_pary_full=[2], nakop_pary_T2019=[1], nakop_chisla_full=[3], nakop_chisla_T2019=[1]))
    rez = pd.DataFrame([dict(h=h, period=per, pravilo=p, m17=0.3) for h in (1, 5) for per in ("full", "full_bez2022", "T2019") for p in ("A2", "P1", PP.META)])
    bez = pd.DataFrame([dict(h=1, period="full", komponenta="f_gru", m17_bez=0.3)])
    pop = T.popytki(rez, bez)
    assert "A2" not in set(pop["pravilo"]) and "P2_Wexp_ur_bez_gru" in set(pop["pravilo"]) and pop["nomer"].tolist() == list(range(1, len(pop) + 1))
    o = T.otkrytiya(pop, k1pop, k1otk)
    assert len(o) == 9 and set(o["vid"]) == {"правило", "мета", "справочно"}
    assert o.iloc[-1]["nakop_pary_full"] == 2 + 3 and o.iloc[-1]["nakop_pary_T2019"] == 1 + 2  # P1, P_meta, bez_gru × full; P1, P_meta × T2019
    assert o.iloc[-1]["nakop_chisla_full"] == 3 + 5 and o.iloc[-1]["nakop_chisla_T2019"] == 1 + 4
