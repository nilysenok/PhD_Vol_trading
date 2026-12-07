"""K41, честность: порча будущих баров (всех бумаг) и чужих бумаг ПОСЛЕ момента решения не меняет отбор `maks_pozicij` и сигналы `vnutri` / `polosa_10m`; контроль — порча бара решения чужой бумаги
(она становится сильнейшей претенденткой) отбор меняет. Момент решения дневного движка — закрытие бара 100 (вход «закрытие t» — бар 100, «следующий бар» — бар 101)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k41 as T
from moex_volatility.kontr.pravila import razryv_otkr, signaly, vnutridnevnye as vn

A4 = {"AFLT": {100: 90.0}, "ALRS": {100: 92.0}, "HYDR": {100: 94.0}, "IRAO": {100: 96.0}}
OZHID = ["AFLT", "ALRS", "HYDR"]


def vhody(x, e):
    """{тикер: бары входа сделок}, вход которых — на баре решения или раньше (решение принято на закрытии 100)."""
    return {t: a[a[:, 0] <= 100 + e][:, 0].tolist() for t, a in T.sdelki(x, e).items() if len(a) and a[0, 0] <= 100 + e}


def istochnik_s_porchej(dips, kogo, porcha):
    """Источник: закрытия бумаг `kogo` после бара 101 заменены на porcha(i) (i — номер бара); остальные — как есть."""
    dfs = {t: T.df_c(np.array([porcha(i) if (t in kogo and i > 101) else x for i, x in enumerate(T.zakrytiya(dips.get(t)))])) for t in T.BUMAGI}
    return signaly.Istochnik(lambda tf: dfs, lambda tf: None, None)


@pytest.mark.parametrize("kogo", [T.BUMAGI, ("LKOH", "MGNT", "SBER", "TATN"), ("IRAO", "AFLT")])
@pytest.mark.parametrize("e", [0, 1])
def test_porcha_budushchih_barov_ne_menyaet_otbor(kogo, e):
    """Закрытия после бара 101 — случайные в 60…140 (у всех бумаг / только у чужих / у претендентов): допущенные на решении — те же три, их входы — на тех же барах."""
    rng = np.random.default_rng(7)
    ryad = rng.uniform(60, 140, 200)
    b = T.baru(T.istochnik(A4), T.pravila(3))
    x = T.baru(istochnik_s_porchej(A4, kogo, lambda i: ryad[i]), T.pravila(3))
    assert vhody(x, e) == vhody(b, e) == {"AFLT": [100.0 + e], "ALRS": [100.0 + e], "HYDR": [100.0 + e]}
    assert sorted(vhody(x, e)) == OZHID


def test_kontrol_porcha_bara_resheniya_chuzhoj_bumagi_menyaet_otbor():
    """Контроль (тест видит порчу): бумага LKOH, не претендовавшая, на баре решения получает провал до 70 — сильнейшая претендентка; отбор при m = 3: LKOH, AFLT, ALRS (HYDR вытеснена)."""
    dips = {**A4, "LKOH": {100: 70.0}}
    x = T.baru(T.istochnik(dips), T.pravila(3))
    assert sorted(vhody(x, 0)) == ["AFLT", "ALRS", "LKOH"] and sorted(vhody(x, 1)) == ["AFLT", "ALRS", "LKOH"]


def test_sila_ne_chitaet_posle_resheniya():
    """Сила сигнала бара решения — |z| на закрытии 100: `maks_pozicij.sily` читает только `zz[бар − e]` (бар решения), порча более поздних баров z не меняет."""
    ist1, ist2 = T.istochnik(A4), istochnik_s_porchej(A4, T.BUMAGI, lambda i: 40.0 + i % 7)
    from moex_volatility.kontr.pravila import maks_pozicij as mp
    for e in (0, 1):
        for t in A4:
            n1, n2 = (signaly.gotovit(i, t, "S1", T.pravila(3), False, "fajl") for i in (ist1, ist2))
            tr = np.array([[100.0 + e, 1.0, 0.0, 0.0]])
            assert mp.sily(n1, tr, e)[0] == mp.sily(n2, tr, e)[0] > 3.5


# ---- сигналы внутридневных блоков -----------------------------------------------------------------------------------------------------------------------------
def dni_vnutri(porcha_posle):
    """Шесть дней с окном [97, 101, 101, 99, 102] (σ ровно 2), день D = 6 с открытием 95, дальше — день 7, искажённый porcha_posle."""
    return [K.pl(c) for c in (100.0, 97.0, 101.0, 101.0, 99.0, 102.0)] + [K.pl(95.0), K.pl(porcha_posle)]


@pytest.mark.parametrize("porcha", [1.0, 95.0, 500.0])
def test_vnutri_ne_chitaet_posle_dnya_D(porcha):
    ist = K.istochnik(dni_vnutri(porcha))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl, kr = razryv_otkr.signal(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr("polosa", 5, 1.5, vnutri=1.0))
    assert dl[6] and not kr[6]


@pytest.mark.parametrize("porcha", [1.0, 95.0, 500.0])
def test_polosa_10m_ne_chitaet_posle_pervogo_bara_dnya_D(porcha):
    """Закрытия баров дня D после первого (и день после D) — порча; открытие первого бара дня D решает сигнал, а закрытие первого бара — нет."""
    d0 = [200.0] * 7 + [100.0, 102.0, 98.0, 101.0, 99.0]
    dni = [K.pl(c) for c in d0[:0]] + [[(c, c, c, c) for c in d0], [(95.0, 95.0, 95.0, porcha)] + [(porcha,) * 4] * 11, K.pl(porcha)]
    ist = K.istochnik(dni)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl, kr = razryv_otkr.signal(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr("polosa_10m", 5, 3.0))
    assert dl[1] and not kr[1]
