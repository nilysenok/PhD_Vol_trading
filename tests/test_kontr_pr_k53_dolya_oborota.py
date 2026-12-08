"""K53: `razryv_otkr.dolya_oborota` {kapital_mln K, dolya q} — размер сделки × m = min(1, q·V / R), R = K·10⁶ / 17 · ves.mnozhitel, V — оборот первого 10-минутного бара дня D (закрытие без поправки × объём).
Известный ответ: V = 1 млн, q = 0,25, K = 10, вес 2,5 → R = 1 470 588, m = 0,17. 17 бумаг, история `HIST20`, день D = 24; бумага с z = −3 открывается в `T49.otkr(3)`, закрытие первого бара = открытие (V = О · объём)."""
import numpy as np
import pytest

import kontr_pr_k53 as H
import kontr_pr_k49 as T49
from moex_volatility.kontr.pravila import vnutridnevnye as vn

T = H.T
O3 = T49.otkr(3.0)
TRI = {t: -3.0 for t in H.BUMAGI[:3]}                    # AFLT, ALRS, HYDR — длинные сигналы
DOLYA = {"kapital_mln": 10, "dolya": 0.25}
VES = {"ves": {"mnozhitel": 2.5}}


def obem_iz(V, ostalnye=1e6, pozdnie=None):
    """Объём бара: первый бар дня D (24) бумаги t даёт оборот V[t] руб. (объём = V / открытие); прочие бары — `ostalnye` (либо pozdnie(t, день, бар))."""
    def f(t, d, b):
        if d == 24 and b == 0 and t in V:
            return V[t] / O3
        return ostalnye if pozdnie is None else pozdnie(t, d, b)
    return f


def razmery(V, dolya=DOLYA, pr_kw=VES, dni=None, ostalnye=1e6, pozdnie=None):
    """{тикер: размер m} S1 по 17 бумагам: V — {тикер: оборот первого бара дня D, руб.}."""
    p = T.pravila(pr_kw=pr_kw, maks_signalov=5, dolya_oborota=dolya)
    return H.razmery(dni or T.dni17(TRI), p, obem_iz(V, ostalnye, pozdnie))


def test_izvestnyj_otvet_m_0_17():
    r = razmery({"AFLT": 1e6, "ALRS": 1e6, "HYDR": 1e6})
    assert r == {t: 0.17 for t in list(TRI)}                                          # R = 10e6 / 17 · 2,5 = 1 470 588,2; q·V = 250 000


def test_bez_vesa_R_menshe_m_bolshe():
    assert set(razmery({t: 1e6 for t in TRI}, pr_kw=None).values()) == {0.425}         # R = 588 235,3: 250 000 / R = 0,425


def test_m_ne_bolshe_edinicy():
    assert set(razmery({t: 1e9 for t in TRI}).values()) == {1.0}                       # q·V = 250 млн ≫ R: размер не больше обычного


def test_m_proporcionalen_oborotu_i_kapital_menyaet_R():
    r = razmery({"AFLT": 1e6, "ALRS": 2e6, "HYDR": 4e6})
    assert r == {"AFLT": 0.17, "ALRS": 0.34, "HYDR": 0.68}
    assert razmery({t: 1e6 for t in TRI}, {"kapital_mln": 100, "dolya": 0.25}) == {t: 0.017 for t in TRI}
    assert razmery({t: 1e6 for t in TRI}, {"kapital_mln": 10, "dolya": 0.10}) == {t: 0.068 for t in TRI}


def test_oborot_nulevoj_ili_ne_opredelen_sdelki_net():
    r = razmery({"AFLT": 0.0, "ALRS": 1e6, "HYDR": float("nan")})
    assert r == {"ALRS": 0.17}


def test_vtbr_do_konsolidacii_delitsya_na_5000():
    dni = T.dni17({"AFLT": -3.0, "VTBR": -3.0})
    r = H.razmery(dni, T.pravila(pr_kw=VES, maks_signalov=5, dolya_oborota=DOLYA), obem_iz({"AFLT": 1e6, "VTBR": 1e6}))
    assert r["AFLT"] == 0.17 and r["VTBR"] == pytest.approx(0.17 / 5000, abs=1e-9) and r["VTBR"] > 0


def test_oba_ispolneniya_dayut_odin_razmer():
    p = T.pravila(pr_kw=VES, maks_signalov=5, dolya_oborota=DOLYA)
    x = T.baru17(T.istochnik(T.dni17(TRI), obem_iz({t: 1e6 for t in TRI})), p, None, tuple(TRI))
    for e in (0, 1):
        assert {round(float(a[0][0, 3]) / (2 * T49.K.COMM), 9) for a in x[3][e].values()} == {0.17}


def test_oborot_tolko_pervogo_bara_ne_dnya_i_ne_proshlyh_dnej():
    baza = razmery({t: 1e6 for t in TRI})
    pozdnie = lambda t, d, b: 1e12 if (d == 24 and b > 0) or d == 23 else 3e5
    assert razmery({t: 1e6 for t in TRI}, ostalnye=3e5, pozdnie=pozdnie) == baza == {t: 0.17 for t in TRI}


def test_kontrol_obem_pervogo_bara_menyaet_m():
    assert razmery({t: 1e6 for t in TRI}) != razmery({t: 1.5e6 for t in TRI})


@pytest.mark.parametrize("seed", range(5))
def test_chestnost_porcha_barov_posle_pervogo_ne_menyaet_m(seed):
    rng = np.random.default_rng(seed)
    dni = T.dni17(TRI)
    isp = {t: [list(d) for d in dd] for t, dd in dni.items()}
    for t in isp:
        for b in range(1, 12):                                                            # бары 1…11 дня D — случайные (цены)
            isp[t][24][b] = (100.0 * rng.uniform(0.7, 1.3),) * 4
    r0 = razmery({t: 1e6 for t in TRI}, dni=dni)
    pozdnie = lambda t, d, b: rng.uniform(1e3, 1e9) if (d == 24 and b > 0) else 1e6
    assert razmery({t: 1e6 for t in TRI}, dni=isp, ostalnye=1e6, pozdnie=pozdnie) == r0 == {t: 0.17 for t in TRI}


def test_umnozhenie_s_vesom_pozitsii_i_komissii_ravnye():
    """Результат, комиссия и позиция сделки умножены на m одинаково (шестой элемент): позиция ряда = m · side."""
    p = T.pravila(pr_kw=VES, maks_signalov=5, dolya_oborota=DOLYA)
    x = T.baru17(T.istochnik(T.dni17(TRI), obem_iz({t: 1e6 for t in TRI})), p, None, tuple(TRI), (0,))
    ref = T.baru17(T.istochnik(T.dni17(TRI), obem_iz({t: 1e6 for t in TRI})), T.pravila(pr_kw=VES, maks_signalov=5), None, tuple(TRI), (0,))
    for t in TRI:
        assert x[2][0][t].sum() == pytest.approx(0.17 * ref[2][0][t].sum(), rel=1e-12)
        assert np.abs(x[0][0][t]).max() == pytest.approx(0.17 * np.abs(ref[0][0][t]).max(), rel=1e-12)


def test_pryamoj_vyzov_bez_dopuska_trebuet_oborot():
    ist = T.istochnik(T.dni17(TRI))
    p = T.pravila(pr_kw=VES, maks_signalov=5, dolya_oborota=DOLYA)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    with pytest.raises(ValueError, match="dolya_oborota"):
        T49.razryv_otkr.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, 0, 0, None, {})
