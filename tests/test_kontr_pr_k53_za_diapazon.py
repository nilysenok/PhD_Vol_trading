"""K53: `razryv_otkr.za_diapazon` (`obe` | `dlinnye`) — покупка только если O(D) < L(D−1), продажа только если O(D) > H(D−1) (строго; дневной бар D−1; `dlinnye` — условие только для покупок); отбор после `maks_signalov`.
История `K.ISTORIYA` (C(D−1) = 101, σ закрытий ≈ 0,0109): открытие 98,98 (−2 %) — покупка, 103,0 (+2 %) — продажа (|z| > 1,5 в обе стороны); вчерашний размах [L, H] задаёт тест."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k50 as T50
import kontr_pr_k53 as H
from moex_volatility.kontr.pravila import variant

T = H.T
OD, OU = 98.98, 103.0


def p_za(vid, **kw):
    return H.pravila_s(okno=5, porog=1.5, **({} if vid is None else {"za_diapazon": vid}), **kw)


def st(o, h, l, vid):
    return H.storona(H.dd_diap(o, h, l), p_za(vid))


def test_baza_bez_polya_obe_storony_torguyut():
    assert st(OD, 105.0, 97.0, None) == 1.0 and st(OU, 105.0, 97.0, None) == -1.0                      # размах вчера [97; 105]: оба открытия внутри — без поля сделка есть


@pytest.mark.parametrize("vid", ["obe", "dlinnye"])
def test_pokupka_tolko_nizhe_vcherashnego_minimuma(vid):
    assert st(OD, 105.0, 97.0, vid) is None                                                            # внутри диапазона — покупки нет
    assert st(OD, 102.0, 100.0, vid) == 1.0                                                            # ниже L = 100 — покупка


def test_prodazha_tolko_vyshe_vcherashnego_maksimuma_pri_obe():
    assert st(OU, 105.0, 97.0, "obe") is None
    assert st(OU, 102.0, 97.0, "obe") == -1.0


def test_dlinnye_ne_deystvuet_na_prodazhi():
    assert st(OU, 105.0, 97.0, "dlinnye") == -1.0                                                      # продажа внутри диапазона всё равно идёт
    assert st(OD, 105.0, 97.0, "dlinnye") is None                                                      # а покупка — нет


def test_granicy_strogie():
    assert st(OD, 105.0, OD, "obe") is None and st(OD, 105.0, OD - 1e-9, "obe") is None and st(OD, 105.0, OD + 1e-9, "obe") == 1.0
    assert st(OU, OU, 97.0, "obe") is None and st(OU, OU - 1e-9, 97.0, "obe") == -1.0


def test_vcherashnij_bar_a_ne_zakrytie():
    """Закрытие D−1 = 101: открытие 98,98 ниже закрытия, но внутри размаха — покупки нет (мутант «сравнение с закрытием» её даёт)."""
    assert OD < 101.0 and st(OD, 105.0, 97.0, "obe") is None


def test_net_vcherashnego_dnya_signala_net():
    dd = [H.den_d(OD)]
    assert H.vhod(dd, p_za("obe")) is None


def test_otbor_posle_maks_signalov():
    shest = {t: -3.0 for t in T.BUMAGI[:6]}
    dni = T.dni17(shest)
    for t in T.BUMAGI[:2]:
        dni[t][23] = [(101.0, 101.0, 80.0, 101.0)] + [(101.0, 101.0, 101.0, 101.0)] * 11               # вчера low 80: открытие внутри диапазона — отбор уберёт двух
    assert set(T.sd17(dni, T.pravila(maks_signalov=5, za_diapazon="obe"))) == set()                    # 6 сигналов до отбора > 5 — сделок нет ни по одной
    assert set(T.sd17(dni, T.pravila(maks_signalov=6, za_diapazon="obe"))) == set(T.BUMAGI[2:6])      # после отбора остаются четыре
    assert set(T.sd17(dni, T.pravila(maks_signalov=6))) == set(T.BUMAGI[:6])


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("o,h,l", [(OD, 102.0, 100.0), (OU, 102.0, 97.0)], ids=["pokupka", "prodazha"])
def test_chestnost_porcha_posle_resheniya(o, h, l, e, seed):
    dd = H.dd_diap(o, h, l, posle=[H.pl(100.0)])
    p = p_za("obe")
    ref = H.vhod(dd, p, e)
    assert ref is not None and H.vhod(T50.isportit(dd, 6, e + 2, seed), p, e) == ref


def test_kontrol_vcherashnij_maksimum_i_minimum_menyayut_otbor():
    assert st(OD, 102.0, 100.0, "obe") == 1.0 and st(OD, 102.0, 98.0, "obe") is None
    assert st(OU, 102.0, 97.0, "obe") == -1.0 and st(OU, 104.0, 97.0, "obe") is None


def test_oshibki_zagruzki():
    for x in ("", "OBE", "dlinnaya", "korotkie", True, 1):
        with pytest.raises(variant.VariantOshibka):
            p_za(x)
