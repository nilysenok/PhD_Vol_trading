"""Круг 10 (Z15, К13): слой Т — сглаживание прогноза во времени по бумаге. Известный ответ «в лоб» (цикл по бумагам), первая строка бумаги и бумага с поздним началом, контроль (предыдущее значение у соседней бумаги по кругу),
0 до 126 известных дат и вне месяца пересчёта, оценка μ на синтетике с известным ответом, «прогноз на d не меняется при подмене будущего»; мутации (а) строка tp > d в оценке μ, (в) сглаживание с прогнозом следующей даты,
(д) сглаживание применено к слагаемому g²; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_m as PM, pravila_t as PT, smes as S
from tests.gl3v_gibrid.test_krug10_m import args, podmena, sint_mt


def sint_t(nt=4, nd=330, seed=1, sd=0.35, tochnyj=False):
    """nt бумаг × будни; истина — медленный случайный ряд (шаг 0,04, общий рынок + свой), прогноз = истина·exp(sd·N) (`tochnyj` — без шума): сглаживание шума выгодно, лаг — нет."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=nd + 1)
    rows = []
    rynok = np.cumsum(rng.normal(0, 0.04, nd))
    for i in range(nt):
        ln = np.log(1e-4) + rynok + np.cumsum(rng.normal(0, 0.04, nd))
        for j in range(nd):
            g = 4e-5 * float(j % 40 == 7 and not tochnyj)  # при точном прогнозе слагаемого g² нет (иначе Э на строках гэпа ≠ rv)
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + 1], rv=np.exp(ln[j]), E0=np.exp(ln[j] + (0.0 if tochnyj else sd * rng.normal())), g2=g))
    d = pd.DataFrame(rows)
    d["E"] = d["E0"] + d["g2"]
    return d


def oracle_t(d, mu, perm=None):
    """ln F* «в лоб»: цикл по датам; состояние бумаги — её последнее сглаженное значение; контроль — состояние бумаги perm[i] на предыдущей дате."""
    lnf = np.log(d["E0"].to_numpy())
    out = np.full(len(d), np.nan)
    state = {}
    for dt in sorted(d["date"].unique()):
        idx = np.flatnonzero((d["date"] == dt).to_numpy())
        old = dict(state)
        for k in idx:
            i = int(d["ticker"].iloc[k])
            p = old.get(i if perm is None else perm[i])
            out[k] = lnf[k] if p is None else (1 - mu) * lnf[k] + mu * p
            state[i] = out[k]
    return out


def test_formula_v_lob_fiksirovannaya_mu():
    d = sint_t()
    T = d["date"].nunique()
    r = PT.sloj_t(*args(d), mu=np.full(T, 0.6))
    np.testing.assert_allclose(np.log(r["E0"]), oracle_t(d, 0.6), atol=1e-12)
    np.testing.assert_allclose(r["E"] / d["E"], r["E0"] / d["E0"], rtol=1e-13)
    np.testing.assert_array_equal(PT.sloj_t(*args(d), mu=np.zeros(T))["E0"], d["E0"].to_numpy())  # μ = 0 — без изменений
    first = d.groupby("ticker").head(1).index
    np.testing.assert_array_equal(r["E0"][first], d.loc[first, "E0"].to_numpy())  # первая строка бумаги не меняется


def test_nebolshoj_primer_rukami_i_bumaga_s_pozdnim_nachalom():
    cal = pd.bdate_range("2018-01-02", periods=5)
    d = pd.DataFrame(dict(ticker=[0, 0, 0, 1, 1], date=[cal[0], cal[1], cal[2], cal[1], cal[2]], tp=[cal[1], cal[2], cal[3], cal[2], cal[3]], rv=1.0, E0=np.exp([0.0, 2.0, 4.0, 10.0, 12.0])))
    d["E"] = d["E0"]
    r = PT.sloj_t(*args(d), mu=np.full(3, 0.5))
    # бумага 0: s0 = 0; s1 = 0,5·2 + 0,5·0 = 1; s2 = 0,5·4 + 0,5·1 = 2,5. Бумага 1 начинается с даты 1: s = 10; затем 0,5·12 + 0,5·10 = 11
    np.testing.assert_allclose(np.log(r["E0"]), [0.0, 1.0, 2.5, 10.0, 11.0], atol=1e-13)


def test_kontrol_predyduschee_znachenie_u_sosednej_bumagi_po_krugu():
    d = sint_t()
    T, nt = d["date"].nunique(), 4
    perm = (np.arange(nt) + 1) % nt
    r = PT.sloj_t(*args(d), mu=np.full(T, 0.6), perm=perm)
    np.testing.assert_allclose(np.log(r["E0"]), oracle_t(d, 0.6, perm), atol=1e-12)
    assert np.abs(r["E0"] / PT.sloj_t(*args(d), mu=np.full(T, 0.6))["E0"] - 1).max() > 1e-3


def test_kandidaty_seti_i_vybor_mu():
    assert len(PT.MU) == 19 and PT.MU[0] == 0.0 and PT.MU[1] == 0.05 and PT.MU[-1] == 0.9
    d = sint_t()
    r = PT.sloj_t(*args(d))
    tab = r["tab"]
    assert (tab.loc[tab["nk"] < 126, "param"] == 0).all() and tab.loc[tab["nk"] >= 126, "param"].max() >= 0.5  # шум прогноза велик, истина медленная — сглаживание выгодно
    mes = np.unique(d["date"].to_numpy("datetime64[ns]")).astype("datetime64[M]")
    for m in np.unique(mes):
        assert len(np.unique(r["mu"][mes == m])) == 1  # μ меняется раз в месяц
    assert (PT.sloj_t(*args(sint_t(tochnyj=True)))["mu"] == 0).all()  # прогноз точный: сглаживание только вредит


def test_mu_ne_zavisit_ot_neizvestnyh_strok():
    d = sint_t()
    D = np.sort(d["date"].unique())
    d2 = d.copy()
    d2.loc[d2["tp"] > D[200], "rv"] *= 5.0
    a, b = PT.sloj_t(*args(d)), PT.sloj_t(*args(d2))
    ok = D <= D[200]
    np.testing.assert_array_equal(a["mu"][ok], b["mu"][ok])


# ---- утечка и мутации -------------------------------------------------------------------------------------------------------------------------
DATY = ("2018-10-15", "2018-11-16", "2019-02-14")


def utechka_t(d, daty, mu=None):
    T = d["date"].nunique()
    kw = dict(mu=None if mu is None else np.full(T, mu))
    a, out = PT.sloj_t(*args(d), **kw), 0.0
    for dt in daty:
        dt = np.datetime64(pd.Timestamp(dt))
        b = PT.sloj_t(*args(podmena(d, dt)), **kw)
        ok = d["date"].to_numpy("datetime64[ns]") <= dt
        out = max(out, *(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in ("E", "E0", "mu_row")))
    return out


def test_utechka_sintetika():
    d = sint_t()
    assert PT.sloj_t(*args(d))["mu"].max() > 0
    assert utechka_t(d, DATY) == 0.0 and utechka_t(d, DATY, mu=0.5) == 0.0


def test_mutaciya_a_mu_s_strokami_tp_bolshe_d(monkeypatch):
    d = sint_t()
    assert utechka_t(d, DATY) == 0.0
    with monkeypatch.context() as mp:  # в оценку μ входят строки с tp до d + 90 дней (в оценку идёт общая функция выбора параметра по известным строкам)
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(90, "D"), side="right"))
        assert utechka_t(d, DATY) > 1e-9


def test_mutaciya_v_sglazhivanie_s_prognozom_sleduyushchej_daty(monkeypatch):
    d = sint_t()
    with monkeypatch.context() as mp:
        mp.setattr(PT, "predyduschee", lambda X, s, t, perm=None: np.broadcast_to(X[min(t + 1, len(X) - 1)], s.shape))
        assert utechka_t(d, DATY, mu=0.5) > 1e-6  # прогнозы date > d подменены — сглаженный ряд на d изменился


def test_mutaciya_d_sglazhivanie_primeneno_k_slagaemomu_g2(monkeypatch):
    d = sint_t()
    T = d["date"].nunique()
    d2 = d.assign(g2=d["g2"] * 3.0, E=lambda x: x["E0"] + x["g2"] * 3.0)
    mu = np.full(T, 0.5)
    a, b = PT.sloj_t(*args(d), mu=mu), PT.sloj_t(*args(d2), mu=mu)
    np.testing.assert_array_equal(a["E0"], b["E0"])  # Э⁰* не зависит от g²
    gap = (d["g2"] > 0).to_numpy()
    np.testing.assert_allclose(a["E"] / d["E"], a["E0"] / d["E0"], rtol=1e-13)
    with monkeypatch.context() as mp:
        mp.setattr(PM, "vhod_sloya", lambda E, E0: E)
        am, bm = PT.sloj_t(*args(d), mu=mu), PT.sloj_t(*args(d2), mu=mu)
    assert gap.any() and np.abs(am["E0"][gap] - bm["E0"][gap]).max() > 1e-6


def test_ploxie_vxody():
    d = sint_t(nd=140)
    a = list(args(d))
    with pytest.raises(ValueError):
        PT.sloj_t(*[x[:0] for x in a])
    bad = list(a)
    bad[4] = a[4].copy()
    bad[4][3] = np.nan
    with pytest.raises(ValueError):
        PT.sloj_t(*bad)
    dup = [np.r_[x, x[:1]] for x in a]  # повтор (ticker, date)
    with pytest.raises(ValueError):
        PT.sloj_t(*dup)
