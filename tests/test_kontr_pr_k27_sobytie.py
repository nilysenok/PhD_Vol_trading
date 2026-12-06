"""K27, G1: событие отсечки — день g, сумма D, цена до разрыва P0 = неисправленное закрытие бара g−1, x = D / P0. Известный ответ руками (сценарий А: P0 = 100, D = 2).
Выплаты одного бара складываются; выплата без бара отсечки в ряду (отсечка после конца ряда, до его начала) события не даёт; мутант «P0 — закрытие дня отсечки» ловится."""
import numpy as np
import pytest

import kontr_pr_k27 as K
from moex_volatility.kontr.pravila import razryv_div_schet as R

N = len(K.A)


def sob(vyplaty, bary=K.A):
    ist = K.istochnik(bary, vyplaty)
    return R.sobytiya(ist, "AFLT", ist.ryad("1d", "osnovnaya", "AFLT", False, "fajl"))


def test_sobytie_g_D_P0_izvestnyj_otvet():
    (g, d, p0), = sob(K.vyplaty((4, 2.0)))
    assert (g, d, p0) == (5, 2.0, 100.0)            # g — первый бар после бара 4; P0 = закрытие бара 4, а не бара 5 (98)
    assert d / p0 == 0.02


def test_vyplaty_odnogo_bara_skladyvayutsya():
    assert sob(K.vyplaty((4, 1.5), (4, 0.5))) == [(5, 2.0, 100.0)]


def test_poslednij_den_na_vyhodnom_daet_bar_otsechki_ponedelnik():
    d = np.datetime64("2015-01-10")                 # суббота: последний день с дивидендом, бар отсечки — понедельник 12.01 (бар 5)
    assert sob({"AFLT": [(d, 2.0)]}) == [(5, 2.0, 100.0)]


@pytest.mark.parametrize("data", ["2014-12-30", "2015-01-20", "2015-02-27", "2016-01-01"])
def test_vyplata_bez_bara_otsechki_sobytiya_ne_daet(data):
    """Последний бар ряда — 11-й (вторник 20.01.2015): последний день с дивидендом 20.01 и позже даёт g ≥ n (отсечка после конца ряда), 30.12.2014 — g = 0."""
    assert sob({"AFLT": [(np.datetime64(data), 2.0)]}) == []
    ist = K.istochnik(K.A, {"AFLT": [(np.datetime64(data), 2.0)]})
    pos, gro, kom, sd = K.baru(ist, K.pravila(), N)
    assert not pos[0]["AFLT"].any() and not pos[1]["AFLT"].any() and len(sd[0]["AFLT"][0]) == 0


def test_tablica_bez_vyplat_bez_sobytij():
    assert sob({"AFLT": []}) == []


def test_mutant_P0_zakrytie_dnya_otsechki_lovitsya():
    ist = K.istochnik(K.A, K.vyplaty((4, 2.0)))
    p = K.pravila()
    nast = K.baru(ist, p, N)
    mut = K.baru(ist, p, N, modul=K.mut("return float(c[g - 1])", "return float(c[g])"))
    assert nast[0][0]["AFLT"][5] == 1.0              # r = (100 − 98) / 2 = 1,0 >= 0,5 — вход
    assert mut[0][0]["AFLT"][5] == 0.0               # P0 = 98 → r = 0 < 0,5 — входа нет: мутант отличается
    assert not np.array_equal(nast[0][0]["AFLT"], mut[0][0]["AFLT"])


def test_p0_neispravlennoe_pri_dividendah():
    """P0 берётся из ряда без поправки, даже когда доход считается по скорректированному ряду (div = True): те же сделки и те же уровни."""
    ist = K.istochnik(K.A, K.vyplaty((4, 2.0)))
    a = K.baru(ist, K.pravila(), N, div=False)
    b = K.baru(ist, K.pravila(), N, div=True)
    for e in (0, 1):
        assert np.array_equal(a[0][e]["AFLT"], b[0][e]["AFLT"])
        assert np.allclose(a[1][e]["AFLT"], b[1][e]["AFLT"], atol=1e-12)
