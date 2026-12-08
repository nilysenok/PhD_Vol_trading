"""K50, `razryv_otkr.povtor`: повторный вход после выхода по цели — условие по закрытию бара k, запас 6 баров после бара входа, цель с бара после входа, цепочка до n, отдельные сделки с комиссией;
после выхода по закрытию дня повтора нет. Известные ответы — `DEN12` (12 баров; блок 72 → 73 по цели U, повтор 74 → 76, повтор 77 → 78) и день из 24 баров (цепочка)."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k50 as T
from moex_volatility.kontr.pravila import razryv_otkr

VN, UD = T.VN, T.UD
P0, P1, P2 = (T.T.pravila(**kw) for kw in ({}, {"povtor": 1}, {"povtor": 2}))
BLOK = T.rt(72, VN, 73, UD, 1)
REP1, REP2 = T.rt(74, 96.0, 76, UD, 1), T.rt(77, 95.0, 78, UD, 1)


def tr(day, p, e=0, **kw):
    return T.tr(T.dd_(day), p, e, **kw)


def den24():
    """24 бара: 0 — вход; нечётные — цель (high 98,7), чётные — возврат (close 96,0 ≤ O)."""
    b = {f"b{i}": (96.0, 98.7, 96.0, 96.0) for i in range(1, 24, 2)}
    return T.den(96.0, 24, b0=T.PLOSKIJ, **b)


def test_bez_polya_odna_sdelka_bloka():
    assert tr(T.DEN12, P0) == [BLOK]


def test_povtor_1_odin_povtor_povtor_2_cepochka_iz_dvuh():
    assert tr(T.DEN12, P1) == [BLOK, REP1]
    assert tr(T.DEN12, P2) == [BLOK, REP1, REP2]                                  # вход в бар 77: после него ровно 6 баров — граница включена


def test_e1_vhod_po_otkrytiyu_sleduyushchego_bara_i_zapas():
    """e = 1: решение по закрытию бара 74, вход по открытию бара 75 (96,0); цель с бара 76; следующий вход был бы в бар 78 (после него 5 баров) — нет."""
    assert tr(T.DEN12, P2, e=1) == [T.rt(73, VN, 73, UD, 1), T.rt(75, 96.0, 76, UD, 1)]


def test_e1_cena_vhoda_otkrytie_sleduyushchego_bara():
    """Закрытие бара решения 96,0, открытие следующего 96,3: e = 0 входит по 96,0, e = 1 — по 96,3 (открытие бара 75)."""
    d = T.den(95.0, b0=T.PLOSKIJ, b1=(VN, 98.7, VN, VN), b2=T.plosk(96.0), b3=T.plosk(96.3), b4=(96.3, 98.6, 96.3, 96.3))
    assert tr(d, P1)[1] == T.rt(74, 96.0, 76, UD, 1) and tr(d, P1, e=1)[1] == T.rt(75, 96.3, 76, UD, 1)


def test_cepochka_ogranichena_chislom_n_na_dline_dnya():
    d = den24()
    ok = [T.rt(72, VN, 73, UD, 1), T.rt(74, 96.0, 75, UD, 1), T.rt(76, 96.0, 77, UD, 1), T.rt(78, 96.0, 79, UD, 1)]
    assert tr(d, P1) == ok[:2] and tr(d, P2) == ok[:3]


def test_posle_vyhoda_po_zakrytiyu_dnya_povtora_net():
    """Цель за день не достигнута, закрытие дня ≤ O на каждом баре: сделка закрыта по закрытию дня — повтора нет."""
    assert tr(T.den(VN), P2) == [T.rt(72, VN, 83, VN, 1)] and tr(T.den(VN), P2, e=1) == [T.rt(73, VN, 83, VN, 1)]


def test_uslovie_po_zakrytiyu_a_ne_po_low():
    """Бар 74: low ниже O, close выше O — условия нет; дальше цена выше O: повтора нет."""
    d = T.den(97.0, b0=T.PLOSKIJ, b1=(VN, 98.7, VN, VN), b2=(97.0, 97.0, 95.5, 97.0))
    assert tr(d, P2) == [BLOK]


def test_korotkaya_storona_zerkalno():
    """Разрыв вверх: короткая; цель U вниз; возврат — закрытие ≥ O; зеркальный день."""
    vv, u = T.T.VVERH, T.T.U_KR
    d = T.den(105.0, b0=(vv,) * 4, b1=(vv, vv, 103.0, vv), b2=T.plosk(107.0), b3=(107.0, 107.0, 103.0, 107.0))
    dd = [K.pl(c) for c in K.ISTORIYA] + [d]
    assert T.tr(dd, P1) == [T.rt(72, vv, 73, u, -1), T.rt(74, 107.0, 75, u, -1)]
    d2 = T.den(105.0, b0=(vv,) * 4, b1=(vv, vv, 103.0, vv), b2=T.plosk(106.0), b3=(106.0, 106.0, 103.0, 106.0))      # закрытие 106,0 < O = 106,17: возврата нет
    assert T.tr([K.pl(c) for c in K.ISTORIYA] + [d2], P1) == [T.rt(72, vv, 73, u, -1)]


def test_zapas_baro_posle_bara_vhoda_6_granica():
    """Возврат в баре 77 (после входа 6 баров) — повтор есть; в баре 78 (5 баров) — нет."""
    def den(b):
        k = {f"b{i}": T.plosk(97.0) for i in range(2, 12)} | {f"b{b}": T.plosk(96.0)}
        return T.den(97.0, b0=T.PLOSKIJ, b1=(VN, 98.7, VN, VN), **k)
    assert [t[0] for t in tr(den(5), P1)] == [72.0, 77.0] and [t[0] for t in tr(den(6), P1)] == [72.0]


def test_cel_s_bara_posle_vhoda_a_ne_s_bara_vhoda():
    """Бар входа (74) имеет high ≥ U, но закрывается ниже: цель в баре входа не считается (вход по закрытию), выход по закрытию дня."""
    d = T.den(96.0, b0=T.PLOSKIJ, b1=(VN, 98.7, VN, VN), b2=(96.0, 98.7, 96.0, 96.0))
    assert tr(d, P1) == [BLOK, T.rt(74, 96.0, 83, 96.0, 1)]


def test_povtor_sdelki_otdelnymi_strokami_s_komissiej():
    x = K.baru(T.T.ist(T.dd_(T.DEN12)), T.T.pravila(povtor=2), razryv_otkr)
    a = x[3][0]["AFLT"][0]
    assert len(a) == 3 and a[:, 0].tolist() == [72.0, 74.0, 77.0]
    assert a[:, 3].tolist() == [pytest.approx(2 * K.COMM)] * 3 and x[2][0]["AFLT"].sum() == pytest.approx(6 * K.COMM)
    assert x[0][0]["AFLT"][72:73].sum() == 1 and x[0][0]["AFLT"][73] == 0 and x[0][0]["AFLT"][74:76].tolist() == [1.0, 1.0]      # позиция только в сделках


def test_maks_signalov_ne_schitaet_povtory():
    ist = T.T.ist(T.dd_(T.DEN12))
    a = razryv_otkr.chislo_signalov(ist, P0, False, "osnovnaya", None)
    assert a == razryv_otkr.chislo_signalov(ist, P2, False, "osnovnaya", None) and sum(a.values()) == 1
