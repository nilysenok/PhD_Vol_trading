"""K35, честность блоков `impuls` и `lozhnyj_proboj`: порча баров бумаги после бара решения (`impuls` — после бара B; `lozhnyj_proboj` — после бара сигнала b) и всех баров будущих дней не меняет
сигналов и входов дней ≤ D; порча дня D и позже не меняет уровни дня D; контроль значимости — порча самого бара решения (и дня D − 1 у уровней) их меняет. Случайные 10-минутные ряды, 80 дней по 12 баров."""
import numpy as np
import pytest

import kontr_pr_k35 as K
from moex_volatility.kontr.pravila import impuls, lozhnyj_proboj as lp, signaly, vnutridnevnye as vn

N = 80


def sluchajnye_dni(seed, n=N, nb=12, shag=0.006):
    rng, c, dni = np.random.default_rng(seed), 100.0, []
    for _ in range(n):
        d = []
        for i in range(nb):
            o = c * np.exp(rng.normal(0, 0.012 if i == 0 else shag))
            c = o * np.exp(rng.normal(0, shag))
            d.append((o, max(o, c) * (1 + abs(rng.normal(0, 0.002))), min(o, c) * (1 - abs(rng.normal(0, 0.002))), c))
        dni.append(d)
    return dni


def portit(df, maska, seed=1):
    d = df.copy()
    k = np.random.default_rng(seed).uniform(0.6, 1.6, int(maska.sum()))
    for c in ("open", "high", "low", "close"):
        d.loc[maska, c] = d.loc[maska, c].values * k
    return d


def ryad(df):
    ist = signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: K.indeks_df(N), None)
    return ist, ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")


def sig_i(df, e):
    ist, vh = ryad(df)
    dl, kr, b = impuls.signal(vh, vn.Dni(vh), impuls.Impuls("z", "10:50", 5, 0.8))
    x = K.baru(ist, K.pravila("impuls", K.ip_(porog=0.8)), impuls, es=(e,))
    return dl.copy(), kr.copy(), x[3][e]["AFLT"][0][:, 0].astype(int).tolist(), b


@pytest.mark.parametrize("e", [0, 1])
def test_impuls_porcha_posle_bara_B_i_budushchih_dnej_ne_menyaet_reshenij(e):
    df = K.df_iz(sluchajnye_dni(21))
    dl, kr, vhody, b = sig_i(df, e)
    dk = next(k for k in range(10, N - 3) if dl[k] or kr[k])
    assert int((dl | kr).sum()) >= 5 and len(vhody) >= 5
    poz = np.arange(len(df))
    dl2, kr2, vhody2, _ = sig_i(portit(df, poz > b[dk]), e)
    assert dl2[:dk + 1].tolist() == dl[:dk + 1].tolist() and kr2[:dk + 1].tolist() == kr[:dk + 1].tolist()
    assert [v for v in vhody if v <= b[dk] + e] == [v for v in vhody2 if v <= b[dk] + e]
    dl3, kr3, _, _ = sig_i(portit(df, poz == b[dk], seed=2), e)                          # контроль значимости: порча самого бара B
    assert (dl3[dk], kr3[dk]) != (dl[dk], kr[dk])


def signaly_lp(df, okno=1):
    ist, vh = ryad(df)
    d, r = vn.Dni(vh), lp.LozhnyjProboj("ekstremum", okno, None, "16:50")
    ln, lv = lp.urovni(vh, d, r)
    vse = [np.ones(vh.n, bool), np.ones(vh.n, bool)]
    res = [None if not (np.isfinite(ln[k]) and np.isfinite(lv[k])) else lp.signaly_dnya(vh, d, k, r, ln[k], lv[k], vse, False, 0) for k in range(d.n)]
    return res, ln, lv, d


@pytest.mark.parametrize("e", [0, 1])
def test_lozhnyj_proboj_porcha_posle_bara_signala_ne_menyaet_signalov_i_vhodov(e):
    df = K.df_iz(sluchajnye_dni(33))
    res, ln, lv, d = signaly_lp(df)
    dk = next(k for k in range(5, N - 3) if res[k] is not None)
    b = res[dk][0]
    assert sum(r is not None for r in res) >= 5
    res2, *_ = signaly_lp(portit(df, np.arange(len(df)) > b))
    assert res2[:dk + 1] == res[:dk + 1]
    x = K.baru(K.istochnik(sluchajnye_dni(33)), K.pravila("lozhnyj_proboj", K.lp_()), lp, es=(e,))[3][e]["AFLT"][0][:, 0].astype(int).tolist()
    spoiled = portit(df, np.arange(len(df)) > b)
    ist2 = signaly.Istochnik(lambda tf: {"AFLT": spoiled}, lambda tf: K.indeks_df(N), None)
    x2 = K.baru(ist2, K.pravila("lozhnyj_proboj", K.lp_()), lp, es=(e,))[3][e]["AFLT"][0][:, 0].astype(int).tolist()
    assert [v for v in x if v <= b + e] == [v for v in x2 if v <= b + e] and (b + e) in x
    res3, *_ = signaly_lp(portit(df, np.arange(len(df)) == b, seed=2))                    # контроль значимости: порча бара сигнала b
    assert res3[dk] != res[dk]


@pytest.mark.parametrize("okno", [1, 3])
def test_lozhnyj_proboj_urovni_dnya_D_ne_zavisyat_ot_dnya_D_i_pozzhe(okno):
    df = K.df_iz(sluchajnye_dni(34))
    _, ln, lv, d = signaly_lp(df, okno)
    dk = 30
    f = int(d.nach[dk])
    _, ln2, lv2, _ = signaly_lp(portit(df, np.arange(len(df)) >= f), okno)
    assert np.array_equal(ln2[:dk + 1], ln[:dk + 1], equal_nan=True) and np.array_equal(lv2[:dk + 1], lv[:dk + 1], equal_nan=True)
    poz = np.arange(len(df))
    _, ln3, lv3, _ = signaly_lp(portit(df, (poz >= d.nach[dk - 1]) & (poz < f), seed=3), okno)   # контроль значимости: порча дня D − 1 меняет уровни дня D
    assert ln3[dk] != ln[dk] or lv3[dk] != lv[dk]
