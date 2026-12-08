"""K50, поле `razryv_otkr.cel_storon`: для покупок `cel` = `dlinnye`, для продаж `cel` = `korotkie`; `cel` блока при `cel_storon` не используется; определение уровня цели — прежнее.
Покупка: C(D−1) = 101, O = VN = 96,07, U(cel) = O + cel·(101 − O): 0,25 → 97,30; 0,5 → 98,54; 0,75 → 99,77; high бара 1 = 98,0 достигает только U(0,25).
Продажа: O = VV = 106,17, U(cel) = O + cel·(101 − O): 0,25 → 104,88; 0,5 → 103,59; 0,75 → 102,22; low бара 1 = 103,0 достигает U(0,25) и U(0,5), но не U(0,75)."""
import math

import pytest

import kontr_pr_k28 as K
import kontr_pr_k50 as T
from moex_volatility.kontr.pravila import razryv_otkr

VN, VV = T.VN, T.T.VVERH


def u(o, cel):
    return o + cel * (101.0 - o)


def dlinnaya():
    return T.dd_(T.den(VN, b1=(VN, 98.0, VN, VN)))


def korotkaya():
    return T.dd_(T.den(VV, b0=(VV,) * 4, b1=(VV, VV, 103.0, VV)))


def sd(dd, e=0, **kw):
    return T.tr(dd, T.T.pravila(**kw), e)


CS = lambda a, b: {"dlinnye": a, "korotkie": b}


def test_pokupka_cel_dlinnye_prodazha_cel_korotkie():
    assert sd(dlinnaya(), cel_storon=CS(0.25, 0.75)) == [T.rt(72, VN, 73, u(VN, 0.25), 1)]            # покупка: 0,25 — цель достигнута
    assert sd(korotkaya(), cel_storon=CS(0.25, 0.75)) == [T.rt(72, VV, 83, VV, -1)]                  # продажа: 0,75 — не достигнута, выход по закрытию дня
    assert sd(dlinnaya(), cel_storon=CS(0.75, 0.25)) == [T.rt(72, VN, 83, VN, 1)]
    assert sd(korotkaya(), cel_storon=CS(0.75, 0.25)) == [T.rt(72, VV, 73, u(VV, 0.25), -1)]


def test_e1_to_zhe_po_storonam():
    assert sd(dlinnaya(), e=1, cel_storon=CS(0.25, 0.75)) == [T.rt(73, VN, 73, u(VN, 0.25), 1)]
    assert sd(korotkaya(), e=1, cel_storon=CS(0.75, 0.25)) == [T.rt(73, VV, 73, u(VV, 0.25), -1)]


def test_cel_bloka_ne_ispolzuetsya_pri_cel_storon():
    for cel in (0.25, 0.5, 0.9, 1.0):
        assert sd(dlinnaya(), cel=cel, cel_storon=CS(0.25, 0.75)) == [T.rt(72, VN, 73, u(VN, 0.25), 1)]
        assert sd(korotkaya(), cel=cel, cel_storon=CS(0.25, 0.5)) == [T.rt(72, VV, 73, u(VV, 0.5), -1)]


def test_odinakovye_celi_ravny_celi_bloka_a_bez_polya_cel_bloka():
    for dd in (dlinnaya(), korotkaya()):
        assert sd(dd, cel_storon=CS(0.5, 0.5)) == sd(dd, cel=0.5)
    assert sd(dlinnaya()) == [T.rt(72, VN, 83, VN, 1)] and sd(dlinnaya(), cel=0.25) == [T.rt(72, VN, 73, u(VN, 0.25), 1)]


def test_s_porog_storon_ili_ves_mnozhitel_i_zapret_korotkih():
    ili = {"sila": "polosa_doh", "okno": 5, "porog": 1.0}
    p = T.T.pravila(cel_storon=CS(0.25, 0.75), porog_storon={"dlinnye": 1.5, "korotkie": 1.5}, ili=ili, zapret_korotkih=True, pr_kw={"ves": {"mnozhitel": 2.0}})
    assert p.razryv_otkr.cel_storon.dlinnye == 0.25
    assert T.tr(dlinnaya(), p) == [T.rt(72, VN, 73, u(VN, 0.25), 1)]


@pytest.mark.parametrize("e", [0, 1])
def test_ryad_pozitsiya_dohod_po_celi_storony(e):
    """Доход покупки до цели 0,25: ln(U / O) в баре выхода; по цели 0,75 тот же день без цели — доход по закрытию дня (0)."""
    p = T.T.pravila(cel_storon=CS(0.25, 0.75))
    x = K.baru(T.T.ist(dlinnaya()), p, razryv_otkr, es=(e,))
    assert x[1][e]["AFLT"].sum() == pytest.approx(math.log(u(VN, 0.25) / VN))
