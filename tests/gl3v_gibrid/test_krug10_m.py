"""Круг 10 (Z15, К13): слой М — стягивание прогноза бумаги к рыночному. Известный ответ «в лоб» (pandas), контроль (сдвиг рыночного ряда на 250 дат), 0 до 126 известных дат и вне месяца пересчёта, оценка λ на
синтетике с известным ответом, «прогноз на d не меняется при подмене rv со строк tp > d и прогнозов со строк date > d»; мутации (а) строка tp > d в оценке λ, (б) рыночное среднее с датами после d и a_i по всей выборке,
(д) стягивание применено к слагаемому g²; плохие входы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_m as PM, smes as S

A_BUMAGI = (-0.3, 0.0, 0.2, 0.5)


def sint_mt(nt=4, nd=330, seed=0, sd=0.3, tochnyj=False, gap=True):
    """nt бумаг × будни подряд (цель — следующий будний день). Истина: ln rv = ln 1e-4 + рынок(дата) + a_i; прогноз = истина·exp(sd·N) (`tochnyj` — без шума). E0 — прогноз без g², E = E0 + g² на строках гэпа (каждая 40-я строка)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=nd + 1)
    rynok = np.cumsum(rng.normal(0, 0.12, nd))
    rows = []
    for i in range(nt):
        for j in range(nd):
            ln = np.log(1e-4) + rynok[j] + A_BUMAGI[i % 4]
            g = 4e-5 * float(gap and j % 40 == 7)
            rows.append(dict(ticker=i, date=cal[j], tp=cal[j + 1], rv=np.exp(ln), E0=np.exp(ln + (0.0 if tochnyj else sd * rng.normal())), g2=g))
    d = pd.DataFrame(rows)
    d["E"] = d["E0"] + d["g2"]
    return d


def args(d):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), d["ticker"].to_numpy(), d["E"].to_numpy(float), d["E0"].to_numpy(float)


def oracle_m(d, lam, sdvig=0):
    """ln F* «в лоб»: (1 − λ)·ln F + λ·(ln F̄ + a_i), F̄ — среднее ln F по бумагам даты (сдвинутое по календарю на `sdvig` дат), a_i — расширяющееся среднее (ln F − ln F̄) бумаги по строкам до текущей включительно."""
    lnf = np.log(d["E0"].to_numpy())
    fb = pd.Series(lnf).groupby(d["date"].to_numpy()).mean()
    fb = pd.Series(np.roll(fb.to_numpy(), sdvig), index=fb.index)
    fbr = fb.reindex(d["date"]).to_numpy()
    a = pd.Series(lnf - fbr).groupby(d["ticker"].to_numpy()).expanding().mean().reset_index(level=0, drop=True).sort_index().to_numpy()
    lam_r = lam if np.isscalar(lam) else np.asarray(lam)
    return (1 - lam_r) * lnf + lam_r * (fbr + a)


# ---- известные ответы -------------------------------------------------------------------------------------------------------------------------
def test_formula_v_lob_fiksirovannaya_lambda():
    d = sint_mt()
    T = d["date"].nunique()
    r = PM.sloj_m(*args(d), lam=np.full(T, 0.4))
    np.testing.assert_allclose(np.log(r["E0"]), oracle_m(d, 0.4), rtol=0, atol=1e-12)
    np.testing.assert_allclose(r["E"] / d["E"], r["E0"] / d["E0"], rtol=1e-13)  # Э умножено на то же отношение
    z0 = PM.sloj_m(*args(d), lam=np.zeros(T))
    np.testing.assert_array_equal(z0["E0"], d["E0"].to_numpy())  # λ = 0 — ряд без изменений
    one = PM.sloj_m(*args(d), lam=np.ones(T))
    np.testing.assert_allclose(np.log(one["E0"]), oracle_m(d, 1.0), atol=1e-12)  # λ = 1 — чистый рыночный ряд + a_i


def test_nebolshoj_primer_rukami():
    cal = pd.bdate_range("2018-01-02", periods=4)
    d = pd.DataFrame(dict(ticker=[0, 0, 1, 1], date=[cal[0], cal[1]] * 2, tp=[cal[1], cal[2]] * 2, rv=1.0, E0=[1.0, 3.0, 4.0, 8.0]))
    d["E"] = d["E0"]
    r = PM.sloj_m(*args(d), lam=np.full(2, 0.5))
    lf = np.log([1.0, 3.0, 4.0, 8.0])  # строки: (бумага 0, дата 0), (0, 1), (1, 0), (1, 1)
    fb0, fb1 = (lf[0] + lf[2]) / 2, (lf[1] + lf[3]) / 2  # ln F̄ по датам
    dev = np.array([lf[0] - fb0, lf[1] - fb1, lf[2] - fb0, lf[3] - fb1])
    a = np.array([dev[0], (dev[0] + dev[1]) / 2, dev[2], (dev[2] + dev[3]) / 2])  # расширяющееся среднее бумаги, включая текущую строку
    fb = np.array([fb0, fb1, fb0, fb1])
    np.testing.assert_allclose(np.log(r["E0"]), 0.5 * lf + 0.5 * (fb + a), atol=1e-14)
    assert np.abs(np.log(r["E0"]) - lf).max() > 0.05  # слой на этом примере не вырожден


def test_kontrol_ryad_rynka_sdvinut_na_250_dat():
    d = sint_mt()
    T = d["date"].nunique()
    r = PM.sloj_m(*args(d), sdvig=PM.SDVIG_KONTROL, lam=np.full(T, 0.6))
    assert PM.SDVIG_KONTROL == 250
    np.testing.assert_allclose(np.log(r["E0"]), oracle_m(d, 0.6, 250), atol=1e-12)
    assert np.abs(r["E0"] / PM.sloj_m(*args(d), lam=np.full(T, 0.6))["E0"] - 1).max() > 1e-3  # контроль отличается от настоящего слоя


def test_a_bumagi_rasshiryayushchee_srednee_vklyuchaya_tekushchuyu():
    dev = np.array([1.0, 3.0, 5.0, 2.0, 4.0])
    np.testing.assert_allclose(PM.a_bumagi(dev, np.array([0, 0, 0, 1, 1])), [1.0, 2.0, 3.0, 2.0, 3.0])


# ---- оценка λ ---------------------------------------------------------------------------------------------------------------------------------
def test_lambda_nol_do_126_izvestnyh_dat_i_postoyanna_v_mesyace():
    d = sint_mt()
    r = PM.sloj_m(*args(d))
    tab = r["tab"]
    assert (tab.loc[tab["nk"] < 126, "param"] == 0).all() and (tab.loc[tab["nk"] >= 126, "param"] > 0).any()
    D = np.unique(d["date"].to_numpy("datetime64[ns]"))
    mes = D.astype("datetime64[M]")
    for m in np.unique(mes):
        assert len(np.unique(r["lam"][mes == m])) == 1  # λ меняется раз в месяц
    assert set(np.round(r["lam"], 2)) <= set(PM.LAMBDA) and len(PM.LAMBDA) == 21 and PM.LAMBDA[1] == 0.05 and PM.LAMBDA[-1] == 1.0


def test_lambda_izvestnyj_otvet_shum_prognoza_i_tochnyj_prognoz():
    d = sint_mt(sd=0.3)
    lam = PM.sloj_m(*args(d))
    pozdno = lam["tab"][lam["tab"]["nk"] >= 126]
    assert pozdno["param"].min() >= 0.5  # прогноз = истина + шум, истина = рынок + a_i: стягивание к рынку выгодно
    t = sint_mt(tochnyj=True)
    assert (PM.sloj_m(*args(t))["lam"] == 0).all()  # прогноз точный: любое стягивание только вредит


def test_lambda_ne_zavisit_ot_neizvestnyh_strok_i_vybiraet_po_izvestnym():
    d = sint_mt()
    D = np.sort(d["date"].unique())
    r1 = PM.sloj_m(*args(d))
    d2 = d.copy()
    d2.loc[d2["tp"] > D[200], "rv"] *= 5.0  # строки с tp после даты 200 неизвестны на датах ≤ 200
    r2 = PM.sloj_m(*args(d2))
    ok = D <= D[200]
    np.testing.assert_array_equal(r1["lam"][ok], r2["lam"][ok])


# ---- утечка и мутации -------------------------------------------------------------------------------------------------------------------------
def podmena(d, dt):
    """Копия: rv со строк tp > d ×3,7; прогнозы со строк date > d × свой случайный множитель строки (0,6…1,6; общий для Э и Э⁰ — иначе при одинаковом множителе у всех бумаг отклонения от рынка не меняются)."""
    x = d.copy()
    x.loc[x["tp"] > dt, "rv"] *= 3.7
    m = (x["date"] > dt).to_numpy()
    k = np.random.default_rng(5).uniform(0.6, 1.6, int(m.sum()))
    x.loc[m, "E"] = x.loc[m, "E"].to_numpy() * k
    x.loc[m, "E0"] = x.loc[m, "E0"].to_numpy() * k
    return x


def utechka_m(d, daty, lam=None):
    """Макс. |Δ| Э*, Э⁰*, λ на строках с датой ≤ d при подмене будущего."""
    T = d["date"].nunique()
    kw = dict(lam=None if lam is None else np.full(T, lam))
    a, out = PM.sloj_m(*args(d), **kw), 0.0
    for dt in daty:
        dt = np.datetime64(pd.Timestamp(dt))
        b = PM.sloj_m(*args(podmena(d, dt)), **kw)
        ok = d["date"].to_numpy("datetime64[ns]") <= dt
        out = max(out, *(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in ("E", "E0", "lam_row")))
    return out


DATY = ("2018-10-15", "2018-11-16", "2019-02-14")  # поправка на синтетике действует с июня 2018 (126 известных дат)


def test_utechka_sintetika_i_prinuditelnaya_lambda():
    d = sint_mt()
    assert PM.sloj_m(*args(d))["lam"].max() > 0
    assert utechka_m(d, DATY) == 0.0 and utechka_m(d, DATY, lam=0.5) == 0.0


def lambda_na_pervom_dne_mesyaca(rv_posle):
    """200 дат одной бумаги; кандидаты: λ = 0 (ln F) и λ = 1 (ln F + 0,5 на строках после первого дня месяца j0, нужного). До j0 кандидаты совпадают, поэтому по известным строкам — ничья (λ = 0);
    строки после j0 различают кандидатов: при rv·e^0,5 лучше второй, при rv — первый. Возвращает λ на j0 (`rv_posle` — множитель rv на строках после j0)."""
    cal = pd.bdate_range("2018-01-02", periods=201)
    D, n = cal[:200], 200
    j0 = int(np.flatnonzero((D.month != np.r_[D.month[1:], 0]) & (np.arange(n) > 130))[0]) + 1  # первая дата месяца после ≥130 известных дат
    assert D[j0].month != D[j0 - 1].month
    after = np.arange(n) >= j0
    lnE = np.full(n, np.log(1e-4))
    rv = np.exp(lnE) * np.where(after, rv_posle, 1.0)
    kand = np.column_stack([lnE, lnE + 0.5 * after])
    r = PM.ocenit_po_mesyacam(D.to_numpy(), cal[1:].to_numpy(), rv, np.exp(lnE), lnE, kand, np.array([0.0, 1.0]))
    return float(r["param"][j0]), j0


def test_mutaciya_a_lambda_s_strokami_tp_bolshe_d(monkeypatch):
    za, _ = lambda_na_pervom_dne_mesyaca(np.exp(0.5))  # строки после j0 «подталкивают» ко второму кандидату
    zb, _ = lambda_na_pervom_dne_mesyaca(1.0)
    assert za == 0.0 and zb == 0.0  # оценка по известным строкам не видит строк после d₀: ничья → первый кандидат, ответ не зависит от будущего
    with monkeypatch.context() as mp:  # мутация: в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, dd: np.searchsorted(tp, np.asarray(dd) + np.timedelta64(30, "D"), side="right"))
        ma, _ = lambda_na_pervom_dne_mesyaca(np.exp(0.5))
        mb, _ = lambda_na_pervom_dne_mesyaca(1.0)
    assert ma == 1.0 and mb == 0.0  # λ стал зависеть от rv после d₀ — тест это ловит


def test_mutaciya_b_rynochnoe_srednee_s_datami_posle_d(monkeypatch):
    d = sint_mt()
    base = PM.rynok_srednee

    def s_budushchim(lnF, dj, T):
        m = base(lnF, dj, T)
        return 0.5 * (m + np.r_[m[1:], m[-1]])  # среднее с рынком следующей даты

    with monkeypatch.context() as mp:
        mp.setattr(PM, "rynok_srednee", s_budushchim)
        assert utechka_m(d, DATY, lam=0.5) > 1e-6


def test_mutaciya_b_a_bumagi_po_vsej_vyborke(monkeypatch):
    d = sint_mt()
    vsya = lambda dev, tid: pd.Series(np.asarray(dev, float)).groupby(np.asarray(tid)).transform("mean").to_numpy()  # noqa: E731
    with monkeypatch.context() as mp:
        mp.setattr(PM, "a_bumagi", vsya)
        assert utechka_m(d, DATY, lam=0.5) > 1e-6


def test_mutaciya_d_styagivanie_primeneno_k_slagaemomu_g2(monkeypatch):
    d = sint_mt()
    T = d["date"].nunique()
    d2 = d.assign(g2=d["g2"] * 3.0, E=lambda x: x["E0"] + x["g2"] * 3.0)  # те же Э⁰, другое слагаемое g²
    lam = np.full(T, 0.5)
    a, b = PM.sloj_m(*args(d), lam=lam), PM.sloj_m(*args(d2), lam=lam)
    np.testing.assert_array_equal(a["E0"], b["E0"])  # Э⁰* не зависит от g²
    gap = (d["g2"] > 0).to_numpy()
    assert gap.any()
    np.testing.assert_allclose(a["E"] / d["E"], a["E0"] / d["E0"], rtol=1e-13)  # g² внутри Э умножается на то же отношение, своей оценки у слагаемого нет
    with monkeypatch.context() as mp:
        mp.setattr(PM, "vhod_sloya", lambda E, E0: E)  # мутация: слой применён к ансамблю с g²
        am, bm = PM.sloj_m(*args(d), lam=lam), PM.sloj_m(*args(d2), lam=lam)
    assert np.abs(am["E0"][gap] - bm["E0"][gap]).max() > 1e-6  # тест ловит: Э⁰* стал зависеть от g²


# ---- плохие входы -----------------------------------------------------------------------------------------------------------------------------
def test_ploxie_vxody():
    d = sint_mt(nd=140)
    a = list(args(d))
    with pytest.raises(ValueError):
        PM.sloj_m(*[x[:0] for x in a])  # пустая лента
    bad = list(a)
    bad[2] = a[2].copy()
    bad[2][3] = 0.0  # нулевой rv
    with pytest.raises(ValueError):
        PM.sloj_m(*bad)
    bad = list(a)
    bad[4] = a[4].copy()
    bad[4][5] = -1.0  # отрицательный прогноз
    with pytest.raises(ValueError):
        PM.sloj_m(*bad)
    perm = np.r_[np.arange(5, len(d)), np.arange(5)]  # строки не по порядку
    with pytest.raises(ValueError):
        PM.sloj_m(*[x[perm] for x in a])
