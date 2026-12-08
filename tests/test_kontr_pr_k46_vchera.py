"""K46: `razryv_otkr.sila = vchera_z` (S1) и `vchera_polosa` (S2) на синтетике с известным ответом — сигнал по вчерашнему дню (сверка с независимой формулой на случайных рядах и руками),
сторона против вчерашнего движения, вход при обоих исполнениях, цель от C(D−1), открытие за целью — сделки нет, дивидендная отсечка, `maks_signalov`."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k46 as T
from moex_volatility.kontr.pravila import razryv_otkr

ZAKR_L = [100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0, 96.0]            # r(D−1) = −4 % при D = 8; σ окна (дни 2…6) ≈ 1,09 %
ZAKR_K = ZAKR_L[:-1] + [105.0]                                              # r(D−1) = +5 %


def den(o, h2=None, l2=None):
    """День D: бар 0 открывается в o (бар 0 — (o, o + 0,5, o − 0,5, o + 0,2)); бар 1 — с high h2 / low l2 (по умолчанию плоский)."""
    b = [(o, o + 0.5, o - 0.5, o + 0.2), (o + 0.2, o + 0.5 if h2 is None else h2, o - 0.5 if l2 is None else l2, o + 0.2)]
    return b + [(o + 0.2,) * 4] * 10


@pytest.mark.parametrize("sila", ["vchera_z", "vchera_polosa"])
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("okno,porog", [(5, 1.0), (10, 1.5), (20, 2.0)])
def test_signal_raven_nezavisimoj_formule_vo_vseh_dnyah(sila, seed, okno, porog):
    zakr = T.zakr_sluchajnye(np.random.default_rng(seed), 80)
    p = T.pravila_vchera(sila, okno=okno, porog=porog)
    dl, kr = T.signal_vchera(zakr[:-1], K.pl(zakr[-1]), p)
    et = T.etalon_vchera_z if sila == "vchera_z" else T.etalon_vchera_polosa
    ozhid = [et(zakr, okno, porog, D) or (False, False) for D in range(len(zakr))]
    assert (dl == np.array([x[0] for x in ozhid])).all() and (kr == np.array([x[1] for x in ozhid])).all()
    assert dl.sum() + kr.sum() > 0


def test_vcherashnij_den_ne_vhodit_v_okno_sigma_ruchnoj_raschet():
    """Окно r(2)…r(6): σ = 0,01090 (ручной); r(D−1) = −4 %: сигнал при порогах до 3,66σ, при 3,7σ — нет. Если бы в окно входил r(D−1), σ ≈ 0,0158 и порог 2,5σ = 3,9 % ещё срабатывал бы, а 3,0σ = 4,7 % — нет."""
    for porog, est in ((3.6, True), (3.7, False)):
        dl, kr = T.signal_vchera(ZAKR_L, K.pl(96.0), T.pravila_vchera("vchera_z", porog=porog))
        assert bool(dl[8]) is est and not kr[8]


def test_z_storona_protiv_vcherashnego_dvizheniya_i_nulevaya_dohodnost():
    dl, kr = T.signal_vchera(ZAKR_L, K.pl(96.0), T.pravila_vchera("vchera_z"))
    assert dl[8] and not kr[8]
    dl, kr = T.signal_vchera(ZAKR_K, K.pl(105.0), T.pravila_vchera("vchera_z"))
    assert kr[8] and not dl[8]
    dl, kr = T.signal_vchera(ZAKR_L[:-1] + [100.0], K.pl(100.0), T.pravila_vchera("vchera_z"))          # r(D−1) = 0
    assert not dl[8] and not kr[8]


def test_polosa_vchera_vne_polosy_pozavchera_vnutri():
    """Окно C(2)…C(6) = 100, 101, 100, 101, 100: SMA 100,4, σ 0,5477; k = 1: полоса [99,85; 100,95]; C(D−2) = 100 внутри, C(D−1) = 96 ниже — длинная; C(D−1) = 105 выше — короткая."""
    p = T.pravila_vchera("vchera_polosa", porog=1.0)
    assert T.signal_vchera(ZAKR_L, K.pl(96.0), p)[0][8] and T.signal_vchera(ZAKR_K, K.pl(105.0), p)[1][8]
    assert not T.signal_vchera(ZAKR_L[:-1] + [100.5], K.pl(100.5), p)[0][8]                              # C(D−1) внутри полосы


def test_polosa_vchera_pozavchera_uzhe_vne_polosy_signala_net():
    """Окно 100, 101, 100, 101, 95: SMA 99,4, σ 2,51, нижняя граница 96,89; C(D−2) = 95 уже ниже, C(D−1) = 94 тоже — полоса пробита не вчера."""
    zakr = [100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 95.0, 94.0]
    dl, _ = T.signal_vchera(zakr[:-1] + [94.0], K.pl(94.0), T.pravila_vchera("vchera_polosa", porog=1.0))
    assert not dl[8]


def test_vhod_zakrytie_t_cel_ot_vcherashnego_zakrytiya():
    """Длинная: U = 96 + 0,5·(100 − 96) = 98; открытие 95 < 98, бар 1 (high 98,5) — выход по цене цели; вход по открытию бара 0 (индекс 96)."""
    p = T.pravila_vchera("vchera_z")
    assert T.sdelki_vchera(ZAKR_L, den(95.0, h2=98.5), p, 0) == [(96, 95.0, 97, pytest.approx(98.0), 1)]


def test_vhod_sleduyushchij_bar_otkrytie_vtorogo_bara():
    p = T.pravila_vchera("vchera_z")
    assert T.sdelki_vchera(ZAKR_L, den(95.0, h2=98.5), p, 1) == [(97, pytest.approx(95.2), 97, pytest.approx(98.0), 1)]


def test_korotkaya_cel_i_vyhod():
    """Короткая: C(D−1) = 105, C(D−2) = 100, U = 102,5; открытие 106; бар 1: low 102 — выход по 102,5."""
    p = T.pravila_vchera("vchera_z")
    assert T.sdelki_vchera(ZAKR_K, den(106.0, l2=102.0), p, 0) == [(96, 106.0, 97, pytest.approx(102.5), -1)]


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("zakr,o", [(ZAKR_L, 98.0), (ZAKR_L, 99.0), (ZAKR_K, 102.5), (ZAKR_K, 102.0)])
def test_otkrytie_za_cel_yu_sdelki_net(zakr, o, e):
    """Длинная: открытие ≥ U = 98 — сделки нет (при 98,0 тоже: граница); короткая: открытие ≤ U = 102,5 — сделки нет."""
    assert T.sdelki_vchera(zakr, den(o), T.pravila_vchera("vchera_z"), e) == []


def test_otkrytie_pered_cel_yu_sdelka_est():
    assert len(T.sdelki_vchera(ZAKR_L, den(97.9), T.pravila_vchera("vchera_z"), 0)) == 1
    assert len(T.sdelki_vchera(ZAKR_K, den(102.6), T.pravila_vchera("vchera_z"), 0)) == 1


def test_bez_celi_vyhod_po_zakrytiyu_dnya():
    s = T.sdelki_vchera(ZAKR_L, den(95.0), T.pravila_vchera("vchera_z", cel=None), 0)
    assert s == [(96, 95.0, 107, pytest.approx(95.2), 1)]


def test_polosa_vchera_sdelka_i_cel():
    p = T.pravila_vchera("vchera_polosa", porog=1.0)
    s = T.sdelki_vchera(ZAKR_L, den(95.0, h2=98.5), p, 0)
    assert [x for x in s if x[0] >= 96] == [(96, 95.0, 97, pytest.approx(98.0), 1)]      # день 7 (C(D−1) = 100,0 → 96 ниже) тоже даёт сигнал по полосе, он раньше дня D


def test_dividendnaya_otsechka_vchera_po_skorrektirovannym_cenam():
    """Выплата 1,5 руб., последний день с дивидендом — день 6 (C = 100), день 7 закрывается 98,5: без поправки r(D−1) = −1,5 % > σ (1,09 %) — длинная; с поправкой r(D−1) = 0 — сигнала нет."""
    zakr, sob = ZAKR_L[:-1] + [98.5], K.vyplaty((6, 1.5))
    p = T.pravila_vchera("vchera_z", porog=1.0)
    assert len(T.sdelki_vchera(zakr, den(95.0), p, 0, sob=sob, div=False)) == 1
    assert T.sdelki_vchera(zakr, den(95.0), p, 0, sob=sob, div=True) == []


def test_maks_signalov_po_bumagam_v_den_d():
    p1, p2 = T.pravila_vchera("vchera_z", maks_signalov=1), T.pravila_vchera("vchera_z", maks_signalov=2)
    dni = T.dni_vchera(ZAKR_L, den(95.0, h2=98.5))
    ist = T.ist_dvuh(dni, dni)
    ch = razryv_otkr.chislo_signalov(ist, p1, False, "osnovnaya", None)
    assert list(ch.values()) == [2]
    assert T.sdelki_vchera(ZAKR_L, den(95.0, h2=98.5), p1, 0, chislo=ch) == []
    assert len(T.sdelki_vchera(ZAKR_L, den(95.0, h2=98.5), p2, 0, chislo=ch)) == 1
