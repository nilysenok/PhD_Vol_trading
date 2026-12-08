"""K56: `razryv_otkr.cel2` {dolya d, cel x} — доля d закрывается на цели U1 (`cel`), остаток 1 − d — на дальней цели U2 = O + x·(C(D−1) − O) либо на закрытии дня; обе части — по правилу уровня (бар открылся не хуже уровня — по открытию, иначе по уровню);
сделка одна (строка сделки одна), комиссия частей в сумме равна комиссии целой сделки; `zapas_do_celi` считается до U1. Известные ответы: длинная и короткая сделка AFLT, D = 6 (бары 72…83), O = VN, U1 = `U_DL`."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k50 as T50
import kontr_pr_k55 as H55
from moex_volatility.kontr.pravila import razryv_otkr

VN, VV, UL, UK = T49.VNIZ, T49.VVERH, T49.U_DL, T49.U_KR
ZAKR = 83
# сценарии длинной сделки: (бары дня D, бар U1, цена U1, бар остатка, цена остатка) при x = 1 (U2 = 101); None — берётся закрытие дня
SC = {
    "tolko_U1": (dict(b1=(VN, 99.0, VN, VN)), 1, UL, ZAKR - 72, VN),
    "U1_i_U2_v_raznyh_barah": (dict(b1=(VN, 99.0, VN, VN), b5=(VN, 101.5, VN, VN)), 1, UL, 5, 101.0),
    "U2_v_tom_zhe_bare": (dict(b2=(VN, 102.0, VN, VN)), 2, UL, 2, 101.0),
    "bar_otkrylsya_za_U2": (dict(b3=(102.0, 102.0, 102.0, 102.0)), 3, 102.0, 3, 102.0),
}


def dd(bary, storona=1):
    return T50.dd_(T50.den(VN if storona > 0 else VV, **bary))


def p_(d, x, **kw):
    return T49.pravila(cel2={"dolya": d, "cel": x}, **kw)


def prognoz(e, bary, d, x=1.0, p=None):
    """(pos, gro, kom, sdel) AFLT по исполнению e; p — набор правил (по умолчанию cel2 d, x)."""
    r = K.baru(T49.ist(dd(bary)), p or p_(d, x), razryv_otkr, es=(e,))
    return r[0][e]["AFLT"], r[1][e]["AFLT"], r[2][e]["AFLT"], r[3][e]["AFLT"][0]


def ozhidanie(e, scen, d, s=1):
    """Независимый ответ: (gro всего, pos, kom) по формулам: две части с общим входом E = VN."""
    _, b1, p1, b2, p2 = scen
    E, ie, n = VN, 72 + e, 84
    gro = s * (d * math.log(p1 / E) + (1 - d) * math.log(p2 / E))
    pos, kom = np.zeros(n), np.zeros(n)
    pos[ie:72 + b1], pos[72 + b1:72 + b2] = s * 1.0, s * (1 - d)
    kom[ie] += K.COMM
    kom[72 + b1] += d * K.COMM
    kom[72 + b2] += (1 - d) * K.COMM
    return gro, pos, kom


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("d", [0.5, 0.33])
@pytest.mark.parametrize("imya", sorted(SC))
def test_dve_chasti_izvestnye_otvety_dlinnaya(imya, d, e):
    pos, gro, kom, sdel = prognoz(e, SC[imya][0], d)
    og, op, ok = ozhidanie(e, SC[imya], d)
    assert len(sdel) == 1 and sdel[0, 2] == pytest.approx(og, rel=1e-12) and sdel[0, 3] == pytest.approx(2 * K.COMM, rel=1e-12)
    assert gro.sum() == pytest.approx(og, rel=1e-12) and np.allclose(pos[:84], op, rtol=1e-12, atol=1e-15) and np.allclose(kom[:84], ok, rtol=1e-12, atol=1e-15)
    assert kom.sum() == pytest.approx(2 * K.COMM, rel=1e-12)                              # комиссия частей = комиссия целой сделки


@pytest.mark.parametrize("e", [0, 1])
def test_x_075_ostatok_na_dalnej_celi_v_pozdnem_bare(e):
    bary = dict(b1=(VN, 99.0, VN, VN), b5=(VN, 99.6, VN, VN), b8=(VN, 99.9, VN, VN))                         # U2 = VN + 0,75·(101 − VN) = 99,77: бар 5 (high 99,6) не доходит, бар 8 (99,9) — доходит
    u2 = VN + 0.75 * (101.0 - VN)
    assert 99.6 < u2 < 99.9
    og, op, ok = ozhidanie(e, (None, 1, UL, 8, u2), 0.5)
    pos, gro, kom, sdel = prognoz(e, bary, 0.5, 0.75)
    assert gro.sum() == pytest.approx(og, rel=1e-12) and np.allclose(pos[:84], op, rtol=1e-12, atol=1e-15) and np.allclose(kom[:84], ok, rtol=1e-12, atol=1e-15) and len(sdel) == 1


@pytest.mark.parametrize("e", [0, 1])
def test_cel_ne_dostignuta_vsya_pozitsiya_na_zakrytii_kak_bez_polya(e):
    bary = dict(b1=(VN, 98.0, VN, VN))                                                                       # high 98 < U1 = 98,54
    a = prognoz(e, bary, 0.5)
    b = prognoz(e, bary, 0.5, p=T49.pravila())
    assert all(np.array_equal(u, w) for u, w in zip(a, b)) and len(a[3]) == 1 and a[3][0, 2] == 0.0


@pytest.mark.parametrize("e", [0, 1])
def test_korotkaya_dve_chasti(e):
    bary = dict(b0=(VV,) * 4, b1=(VV, VV, 103.0, VV), b5=(VV, VV, 100.5, VV))                                 # U1_kr = 103,6: бар 1 (low 103) достигает; U2 = 101: бар 5 (low 100,5) достигает
    E, d, ie = VV, 0.5, 72 + e
    dd_ = T50.dd_(T50.den(VV, **bary))
    r = K.baru(T49.ist(dd_), p_(d, 1.0), razryv_otkr, es=(e,))
    gro, sdel = r[1][e]["AFLT"], r[3][e]["AFLT"][0]
    og = -(d * math.log(UK / E) + (1 - d) * math.log(101.0 / E))
    assert len(sdel) == 1 and sdel[0, 1] == -1.0 and gro.sum() == pytest.approx(og, rel=1e-12) and sdel[0, 3] == pytest.approx(2 * K.COMM, rel=1e-12)
    pos = np.zeros(84)
    pos[ie:73], pos[73:77] = -1.0, -0.5                                                                       # часть 1 закрыта на баре 1 (73), остаток — на баре 5 (77)
    assert np.array_equal(r[0][e]["AFLT"][:84], pos)


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(SC))
def test_chislo_sdelok_i_vhod_ne_menyayutsya(imya, e):
    a = prognoz(e, SC[imya][0], 0.5)[3]
    b = prognoz(e, SC[imya][0], 0.5, p=T49.pravila())[3]
    assert len(a) == len(b) == 1 and a[0, :2].tolist() == b[0, :2].tolist()


def test_zapas_do_celi_schitaetsya_do_U1_a_ne_do_U2():
    """e = 1: запас до U1 = 1,2045 %; до U2 (x = 1: 101) — около 2,2 %: при пороге 1,5 сделки нет."""
    u1_zapas = H55.zapas_ruchnoj(98.80, 99.99, 1)
    assert 1.2 < u1_zapas < 1.3
    est = lambda x, **kw: H55.H.vhod(H55.dd_zapas(98.98, 99.50, 98.80), H55.p_zapas(x, **kw), 1) is not None
    cel2 = {"cel2": {"dolya": 0.5, "cel": 1.0}}
    assert est(1.2, **cel2) and not est(1.5, **cel2) and est(1.2) and not est(1.5)


def test_pustaya_lenta_bez_dnya_d_sdelok_net():
    r = K.baru(T49.ist([K.pl(c) for c in K.ISTORIYA]), p_(0.5, 1.0), razryv_otkr, es=(0, 1))
    assert all(len(r[3][e]["AFLT"][0]) == 0 and not r[1][e]["AFLT"].any() for e in (0, 1))
