"""K49: общий код показателей (`pokazateli.dnevnoj`, `chislo_sdelok`, `metriki.metriki_bumagi`) для сделки длиннее дня (`uderzhanie_dnej`) и для сделок второго дня (`vtoroj_den`): экспозиция по барам,
дневной ряд, число сделок (строки массива), число входов `sdelok_v_god`. Общий код правки не потребовал; свойство `sdelok_v_god` — число серий подряд идущих дней с позицией — зафиксировано (см. тест)."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T
from moex_volatility.kontr import metriki
from moex_volatility.kontr.pravila import pokazateli, razryv_otkr

COMM = K.COMM
VN = T.VNIZ
D6 = [(VN, VN, VN, VN)] * 11 + [(VN, 97.0, VN, 97.0)]                      # день D: закрытие 97,0 (ниже цели 98,54)
D7 = T.pl(97.5)                                                            # день D+1: открытие 97,5 (ночной разрыв +0,5 %), цель не достигнута, закрытие 97,5


def dd():
    return [K.pl(c) for c in K.ISTORIYA] + [D6, D7]


def posle(p, e=0):
    ist = T.ist(dd())
    x = K.baru(ist, p, razryv_otkr)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return x, pokazateli.dnevnoj(vh.t, x[0][e]["AFLT"], x[1][e]["AFLT"], x[2][e]["AFLT"], 0, vh.n), vh


def vhody(ry):
    """Число входов, как считает `metriki_bumagi`: сделок в год × длина периода в годах."""
    mt = metriki.metriki_bumagi(ry["q"], ry["net"])
    return round(mt["sdelok_v_god"] * max(len(ry["net"]) / metriki.BPY, 0.01))


def test_eksponiciya_po_barami_uderzhaniya():
    """Позиция на конец бара: день D — все 12 баров (позиция держится), день D+1 — 11 из 12 (на конец бара выхода позиции нет). Без удержания: D — 11 из 12, D+1 — 0."""
    _, ry, _ = posle(T.pravila(uderzhanie_dnej=1))
    assert list(ry["poz"][-2:]) == [pytest.approx(1.0), pytest.approx(11 / 12)] and (ry["poz"][:-2] == 0).all()
    _, r0, _ = posle(T.pravila())
    assert list(r0["poz"][-2:]) == [pytest.approx(11 / 12), 0.0]


def test_dnevnoj_ryad_den_d_ot_vhoda_do_zakrytiya_d_den_d1_ot_zakrytiya_do_vyhoda():
    x, ry, _ = posle(T.pravila(uderzhanie_dnej=1))
    assert ry["net"][-2] == pytest.approx(math.log(97.0 / VN) - COMM) and ry["net"][-1] == pytest.approx(math.log(97.5 / 97.0) - COMM)       # переоценка по закрытиям; комиссия — вход в D, выход в D+1
    assert ry["net"][-2:].sum() == pytest.approx(math.log(97.5 / VN) - 2 * COMM)


def test_chislo_sdelok_i_stolbcy_massiva_odna_sdelka_na_dva_dnya():
    x, ry, _ = posle(T.pravila(uderzhanie_dnej=1))
    sd = x[3][0]["AFLT"][0]
    assert pokazateli.chislo_sdelok(sd) == 1 and sd.shape == (1, 4)
    assert sd[0, 0] == 72 and sd[0, 1] == 1 and sd[0, 2] == pytest.approx(math.log(97.5 / VN)) and sd[0, 3] == pytest.approx(2 * COMM)       # доход — за всё удержание, комиссия — вход и выход
    assert pokazateli.sdelki_itogi(sd) == (1, pytest.approx(math.log(97.5 / VN) * 100), pytest.approx((math.log(97.5 / VN) - 2 * COMM) * 100))
    assert vhody(ry) == 1                                                                                                   # серия двух дней с позицией — один вход


def test_vtoroj_den_dobavit_dve_sdelki_a_sdelok_v_god_schitaet_serii_dnej():
    """`dobavit`: две сделки (строки массива — 2; позиция в D и D+1). Свойство общего кода: `sdelok_v_god` — число серий подряд идущих дней с позицией, поэтому подряд идущие сделки дают один вход
    (так же считаются и прежние сделки в соседние дни); `sdelok_vsego` (строки массива) — 2."""
    x, ry, _ = posle(T.pravila(vtoroj_den="dobavit"))
    assert pokazateli.chislo_sdelok(x[3][0]["AFLT"][0]) == 2 and list(ry["poz"][-2:]) == [pytest.approx(11 / 12)] * 2
    assert vhody(ry) == 1                                                                                                   # фиксируем свойство; вне владения K49 (`metriki.py`)
    xt, rt, _ = posle(T.pravila(vtoroj_den="tolko"))
    assert pokazateli.chislo_sdelok(xt[3][0]["AFLT"][0]) == 1 and list(rt["poz"][-2:]) == [0.0, pytest.approx(11 / 12)] and vhody(rt) == 1


def test_srez_sdelok_po_periodu_vhod_v_period():
    """Сделка, перешедшая через ночь, попадает в период целиком по бару входа (`baru`: сделки со входом в [pa, pb))."""
    ist = T.ist(dd())
    n = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya").n
    p = T.pravila(uderzhanie_dnej=1)
    a = razryv_otkr.baru(ist, "S1", p, (0,), ("AFLT",), COMM, 0, False, "osnovnaya", {"AFLT": (0, 80)})
    b = razryv_otkr.baru(ist, "S1", p, (0,), ("AFLT",), COMM, 0, False, "osnovnaya", {"AFLT": (73, n)})
    assert len(a[3][0]["AFLT"][0]) == 1 and len(b[3][0]["AFLT"][0]) == 0
