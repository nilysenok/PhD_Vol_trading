"""Круг 11 (Z16, К14): слой Рс — расхождение трёх компонент как признак режима. s² «в лоб» (ddof = 0), известный ответ «в лоб» для множителя, ручной пример, контроль (сдвиг s² на 250 строк по бумагам), 0 до 126 известных дат,
оценка γ на синтетике с известным ответом (режим расхождения; постоянное расхождение — γ = 0), «прогноз на d не меняется при подмене rv со строк tp > d и прогнозов со строк date > d»; мутации (а) строка tp > d в оценке γ,
(б) s̄² по всей выборке, (е) слой применён к слагаемому g²; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_p as PP, pravila_rs as PS, smes as S


def sint_rs(nt=4, nd=330, seed=0, rezhim=True, postoyannoe=False):
    """nt бумаг × будни подряд. Режим q = 1 в чётных блоках по 40 дат: в нём ln прогнозов трёх компонент расходятся (sd 0,55 против 0,05) и rv выше (×e^0,6). `postoyannoe` — расхождение компонент одно и то же
    (−d, 0, +d): s² постоянна. E0 — геометрическое среднее трёх компонент, E = E0 + g² на строках гэпа (каждая 40-я)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=nd + 1)
    q = ((np.arange(nd) // 40) % 2).astype(float) if rezhim else np.zeros(nd)
    lvl = np.cumsum(rng.normal(0, 0.03, nd))
    rows = []
    for i in range(nt):
        for j in range(nd):
            base, sd = np.log(1e-4) + lvl[j], 0.05 + 0.5 * q[j]
            ln = base + (np.array([-0.1, 0.0, 0.1]) if postoyannoe else sd * rng.normal(size=3))
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + 1], rv=np.exp(base + 0.6 * q[j] + 0.2 * rng.normal()), E0=float(np.exp(ln.mean())), g2=4e-5 * float(j % 40 == 7), **dict(zip(PP.BAZA, np.exp(ln)))))
    d = pd.DataFrame(rows)
    d["E"] = d["E0"] + d["g2"]
    return d


def args(d):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["ticker"].to_numpy(), d["E"].to_numpy(float), d["E0"].to_numpy(float), PS.s2_ryada(d)


def oracle_rs(d, gamma, sdvig=0):
    """ln F* «в лоб»: s² — np.var (ddof = 0) трёх ln компонент строки (сдвинут по бумагам на `sdvig` строк), s̄² на дату строки — среднее s² по всем строкам с датой ≤ даты строки (цикл), ln F* = ln F + γ·(s² − s̄²)."""
    s2 = np.array([np.var(np.log([r[c] for c in PP.BAZA])) for _, r in d.iterrows()])
    if sdvig:
        for t in d["ticker"].unique():
            m = (d["ticker"] == t).to_numpy()
            s2[m] = np.roll(s2[m], sdvig)
    dates = d["date"].to_numpy()
    sb = np.array([s2[dates <= dt].mean() for dt in dates])
    return np.log(d["E0"].to_numpy()) + gamma * (s2 - sb)


# ---- известные ответы -------------------------------------------------------------------------------------------------------------------------
def test_s2_dispersiya_ddof_nol_v_lob():
    df = pd.DataFrame({"f_harj": [np.exp(0.0), np.exp(1.0)], "f_lgbm": [np.exp(1.0), np.exp(1.0)], "f_xgb": [np.exp(2.0), np.exp(1.0)]})
    np.testing.assert_allclose(PS.s2_ryada(df), [2.0 / 3.0, 0.0], atol=1e-14)  # ln = (0, 1, 2): среднее 1, сумма квадратов 2, делим на 3 (ddof = 0)
    d = sint_rs(nd=40)
    np.testing.assert_allclose(PS.s2_ryada(d), [np.var(np.log(r[list(PP.BAZA)].to_numpy(float))) for _, r in d.iterrows()], rtol=1e-12)


def test_formula_v_lob_fiksirovannaya_gamma():
    d = sint_rs()
    T = d["date"].nunique()
    r = PS.sloj_rs(*args(d), gamma=np.full(T, 0.75))
    np.testing.assert_allclose(np.log(r["E0"]), oracle_rs(d, 0.75), rtol=0, atol=1e-12)
    np.testing.assert_allclose(r["E"] / d["E"], r["E0"] / d["E0"], rtol=1e-13)  # Э умножено на то же отношение
    assert np.abs(np.log(r["E0"] / d["E0"])).max() > 1e-3  # слой не вырожден
    np.testing.assert_array_equal(PS.sloj_rs(*args(d), gamma=np.zeros(T))["E0"], d["E0"].to_numpy())  # γ = 0 — без изменений
    assert PS.GAMMA[1] == 0.25 and PS.GAMMA[-1] == 3.0 and len(PS.GAMMA) == 13


def test_nebolshoj_primer_rukami():
    cal = pd.bdate_range("2018-01-02", periods=4)
    s2 = np.array([0.4, 0.1, 0.1, 0.1, 0.7, 0.1])  # бумага 0: даты 0–2; бумага 1: даты 0–2
    d = pd.DataFrame(dict(ticker=[0, 0, 0, 1, 1, 1], date=list(cal[:3]) * 2, tp=list(cal[1:]) * 2, rv=1.0, E0=1.0, **{c: 1.0 for c in PP.BAZA}))  # s² задан руками ниже (компоненты — заглушка для `args`)
    d["E"] = d["E0"]
    a = list(args(d))
    a[-1] = s2
    r = PS.sloj_rs(*a, gamma=np.full(3, 2.0))
    # s̄² по датам: (0,4 + 0,1)/2 = 0,25; (0,4 + 0,1 + 0,1 + 0,7)/4 = 0,325; сумма всех шести / 6 = 1,5/6 = 0,25
    sb = np.array([0.25, 0.325, 0.25])
    np.testing.assert_allclose(np.log(r["E0"]), 2.0 * (s2 - np.tile(sb, 2)), atol=1e-14)
    np.testing.assert_allclose(r["u"], [0.15, -0.225, -0.15, -0.15, 0.375, -0.15], atol=1e-14)


def test_kontrol_s2_sdvinut_na_250_strok_po_bumagam():
    d = sint_rs()
    T = d["date"].nunique()
    r = PS.sloj_rs(*args(d), sdvig=PS.SDVIG_KONTROL, gamma=np.full(T, 0.5))
    assert PS.SDVIG_KONTROL == 250
    np.testing.assert_allclose(np.log(r["E0"]), oracle_rs(d, 0.5, 250), atol=1e-12)
    assert np.abs(r["E0"] / PS.sloj_rs(*args(d), gamma=np.full(T, 0.5))["E0"] - 1).max() > 1e-3


# ---- оценка γ ---------------------------------------------------------------------------------------------------------------------------------
def test_gamma_nol_do_126_izvestnyh_dat_i_postoyanna_v_mesyace():
    d = sint_rs()
    r = PS.sloj_rs(*args(d))
    tab = r["tab"]
    assert (tab.loc[tab["nk"] < 126, "param"] == 0).all() and (tab.loc[tab["nk"] >= 126, "param"] > 0).any()
    D = np.unique(d["date"].to_numpy("datetime64[ns]"))
    mes = D.astype("datetime64[M]")
    for m in np.unique(mes):
        assert len(np.unique(r["gamma"][mes == m])) == 1
    assert set(np.round(r["gamma"], 2)) <= set(PS.GAMMA)


def test_gamma_izvestnyj_otvet_rezhim_rashozhdeniya_i_postoyannoe_rashozhdenie():
    d = sint_rs()
    r = PS.sloj_rs(*args(d))
    assert r["tab"].loc[r["tab"]["nk"] >= 126, "param"].min() >= 1.0  # в режиме расхождения компонент rv выше: множитель > 1 выгоден
    late = (d["date"] >= np.sort(d["date"].unique())[140]).to_numpy()
    ql = lambda f: (lambda q: q - np.log(q) - 1)(d["rv"].to_numpy()[late] / f[late])  # noqa: E731
    assert ql(d["E0"].to_numpy()).mean() - ql(r["E0"]).mean() > 0.02
    c = sint_rs(postoyannoe=True)  # s² постоянна: s² − s̄² = 0, все кандидаты совпадают, ничья — γ = 0
    rc = PS.sloj_rs(*args(c))
    assert (rc["gamma"] == 0).all() and np.abs(rc["u"]).max() < 1e-12
    np.testing.assert_array_equal(rc["E0"], c["E0"].to_numpy())


# ---- утечка и мутации -------------------------------------------------------------------------------------------------------------------------
def podmena(d, dt):
    """Копия: rv со строк tp > d ×3,7; каждая из трёх компонент со строк date > d — на свой случайный множитель (s² будущих строк меняется), Э⁰ и Э пересчитаны."""
    x = d.copy()
    x.loc[x["tp"] > dt, "rv"] *= 3.7
    m = (x["date"] > dt).to_numpy()
    k = np.random.default_rng(5).uniform(0.5, 1.8, (int(m.sum()), 3))
    x.loc[m, list(PP.BAZA)] = x.loc[m, list(PP.BAZA)].to_numpy() * k
    x.loc[m, "E0"] = np.exp(np.log(x.loc[m, list(PP.BAZA)].to_numpy()).mean(axis=1))
    x.loc[m, "E"] = x.loc[m, "E0"].to_numpy() + x.loc[m, "g2"].to_numpy()
    return x


def utechka_rs(d, daty, gamma=None):
    T = d["date"].nunique()
    kw = dict(gamma=None if gamma is None else np.full(T, gamma))
    a, out = PS.sloj_rs(*args(d), **kw), 0.0
    for dt in daty:
        dt = np.datetime64(pd.Timestamp(dt))
        b = PS.sloj_rs(*args(podmena(d, dt)), **kw)
        ok = d["date"].to_numpy("datetime64[ns]") <= dt
        out = max(out, *(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in ("E", "E0", "gamma_row")))
    return out


DATY = ("2018-10-15", "2018-11-16", "2019-02-14")


def test_utechka_sintetika_i_prinuditelnaya_gamma():
    assert PS.sloj_rs(*args(sint_rs()))["gamma"].max() > 0
    assert utechka_rs(sint_rs(), DATY) == 0.0 and utechka_rs(sint_rs(), DATY, gamma=1.0) == 0.0


def gamma_na_pervom_dne_mesyaca(posle):
    """Одна бумага, 200 дат; s² = 0,1·(j mod 2) (u = s² − s̄² ≈ ±0,05 ≠ 0). До первого дня месяца j0 (после ≥ 130 известных дат) rv = F, поэтому любое γ > 0 только вредит и по известным строкам γ = 0;
    после j0 rv = F·exp(posle·u): при `posle` = 1 выгодно γ = 1. Возвращает γ на j0."""
    cal = pd.bdate_range("2018-01-02", periods=201)
    D, n = cal[:200], 200
    j0 = int(np.flatnonzero((D.month != np.r_[D.month[1:], 0]) & (np.arange(n) > 130))[0]) + 1
    s2 = 0.1 * (np.arange(n) % 2)
    u = s2 - s2.cumsum() / (np.arange(n) + 1)
    E0 = np.full(n, 1e-4)
    rv = E0 * np.exp(posle * u * (np.arange(n) >= j0))
    return float(PS.sloj_rs(D.to_numpy(), cal[1:].to_numpy(), rv, np.zeros(n, int), E0, E0, s2)["gamma"][j0])


def test_mutaciya_a_gamma_s_strokami_tp_bolshe_d(monkeypatch):
    assert gamma_na_pervom_dne_mesyaca(1.0) == 0.0 and gamma_na_pervom_dne_mesyaca(0.0) == 0.0  # по известным строкам ответ не зависит от будущего
    with monkeypatch.context() as mp:  # мутация: в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(30, "D"), side="right"))
        ma, mb = gamma_na_pervom_dne_mesyaca(1.0), gamma_na_pervom_dne_mesyaca(0.0)
    assert ma > 0.0 and mb == 0.0  # γ стала зависеть от rv после d₀ — тест это ловит


def test_mutaciya_b_s2_cherta_po_vsej_vyborke(monkeypatch):
    d = sint_rs()
    with monkeypatch.context() as mp:
        mp.setattr(PS, "s2_proshloe", lambda s2, dj, T: np.full(len(s2), float(np.mean(s2))))  # мутация: s̄² — среднее по всей выборке
        assert utechka_rs(d, DATY, gamma=1.0) > 1e-6


def test_mutaciya_e_mnozhitel_primenen_k_slagaemomu_g2(monkeypatch):
    d = sint_rs()
    T = d["date"].nunique()
    d2 = d.assign(g2=d["g2"] * 3.0, E=lambda x: x["E0"] + x["g2"] * 3.0)
    gam = np.full(T, 1.0)
    a, b = PS.sloj_rs(*args(d), gamma=gam), PS.sloj_rs(*args(d2), gamma=gam)
    np.testing.assert_array_equal(a["E0"], b["E0"])  # Э⁰* не зависит от g²
    gap = (d["g2"] > 0).to_numpy()
    assert gap.any()
    np.testing.assert_allclose(a["E"] / d["E"], a["E0"] / d["E0"], rtol=1e-13)
    with monkeypatch.context() as mp:
        mp.setattr(PS, "vhod_sloya", lambda E, E0: E)  # мутация: слой применён к ансамблю с g²
        am, bm = PS.sloj_rs(*args(d), gamma=gam), PS.sloj_rs(*args(d2), gamma=gam)
    assert np.abs(am["E0"][gap] - bm["E0"][gap]).max() > 1e-6


# ---- плохие входы -----------------------------------------------------------------------------------------------------------------------------
def test_ploxie_vxody():
    d = sint_rs(nd=140)
    a = list(args(d))
    with pytest.raises(ValueError):
        PS.sloj_rs(*[x[:0] for x in a])  # пустая лента
    bad = list(a)
    bad[2] = a[2].copy()
    bad[2][3] = 0.0
    with pytest.raises(ValueError):
        PS.sloj_rs(*bad)
    bad = list(a)
    bad[5] = a[5].copy()
    bad[5][5] = -1.0
    with pytest.raises(ValueError):
        PS.sloj_rs(*bad)
    perm = np.r_[np.arange(5, len(d)), np.arange(5)]
    with pytest.raises(ValueError):
        PS.sloj_rs(*[x[perm] for x in a])
    with pytest.raises(ValueError):
        PS.s2_ryada(d.assign(f_xgb=0.0))  # нулевая компонента
