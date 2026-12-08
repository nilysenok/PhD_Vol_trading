"""K61: `razryv_otkr.dobor` — известные ответы на синтетике: уровень от фактической цены входа E, размер разрыва G, добор только после бара входа и не позже бара 16:00, один на сделку,
L и цель в одном баре — добора нет, правило уровня (касание — по L, открытие за уровнем — по открытию), добавленная часть: доход от цены добора до цены выхода, комиссия по её обороту, экспозиция, исход дня `ves.posle`."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k61 as H
from moex_volatility.kontr.pravila import ves_dnya, vnutridnevnye as vn

VN, VV, U = T49.VNIZ, T49.VVERH, T49.U_DL
DOB = {"shag": 0.5, "dolya": 0.3}
L = H.uroven(0.5)
L_KR = H.uroven(0.5, kratko=True)
PX = float(VN)


def bar(o=None, h=None, l=None, c=None):
    o = VN if o is None else o
    return (o, o if h is None else h, o if l is None else l, o if c is None else c)


def sd(d, e=0, dob=DOB, n=None, **kw):
    return H.sdelki(H.dni(d, n), H.pravila(dob, **kw), e)


def chist(x):
    """Записи сделки с ценами float (без numpy)."""
    return [tuple(float(y) if not isinstance(y, (bool, int)) else y for y in s) for s in x]


@pytest.mark.parametrize("e,vhod", [(0, 0), (1, 1)])
def test_dobor_kasanie_urovnya_po_urovnyu(e, vhod):
    x = chist(sd(H.den(b2=bar(l=L - 0.1)), e))
    assert x == [(H.BAR_D + vhod, PX, H.BAR_D + 11, PX, 1), (H.BAR_D + 2, L, H.BAR_D + 11, PX, 1, 0.3, True)]
    assert len(sd(H.den(b2=bar(l=L - 0.1)), e, None)) == 1                               # без поля — одна запись


def test_dobor_otkrytie_za_urovnem_po_otkrytiyu():
    x = chist(sd(H.den(b2=bar(o=L - 1.0, l=L - 2.0, h=L - 0.5, c=L - 1.5))))
    assert x[1][:2] == (H.BAR_D + 2, L - 1.0)
    x = chist(sd(H.den(b2=bar(o=L, l=L - 0.1))))                                       # открытие ровно на L — цена L
    assert x[1][:2] == (H.BAR_D + 2, L)


def test_uroven_ot_ceny_vhoda_a_ne_ot_otkrytiya_dnya():
    """e = 1: E = открытие второго бара (VN − 0,5): L = E − 0,5·G; бар 2 с low между L и «L от открытия дня» добора не даёт, бар 3 ниже L — даёт."""
    E = VN - 0.5
    L1 = E - 0.5 * H.G
    assert L1 < L
    d = dict(b1=bar(o=E, h=E, l=E, c=E), b2=bar(o=E, h=E, l=(L1 + L) / 2, c=E), b3=bar(o=E, h=E, l=L1 - 0.01, c=E))
    x = chist(H.sdelki(H.dni(H.den(**d)), H.pravila(DOB), 1))
    assert x[0][:2] == (H.BAR_D + 1, E) and x[1][:2] == (H.BAR_D + 3, L1)


def test_razmer_razryva_v_cene_a_ne_v_dolyah():
    """G = |O − C(D−1)| в цене: при shag 1,0 уровень на одном G ниже E; shag 0,25 — на четверти."""
    for a in (0.25, 1.0):
        x = chist(sd(H.den(b4=bar(l=H.uroven(a) - 0.01)), dob={"shag": a, "dolya": 0.3}))
        assert x[1][:2] == (H.BAR_D + 4, H.uroven(a)) and math.isclose(H.uroven(a), VN - a * (101.0 - VN))


@pytest.mark.parametrize("e", [0, 1])
def test_dobor_ne_v_bare_vhoda(e):
    bary = {"b0": bar(l=L - 1.0)} if e == 0 else {"b0": bar(l=L - 1.0), "b1": bar(l=L - 1.0)}      # e = 0: бар входа 0; e = 1: бар входа 1 (бар 0 — до входа)
    assert len(sd(H.den(**bary), e)) == 1
    assert len(sd(H.den(**bary, b2=bar(l=L - 1.0)), e)) == 2                            # со следующего бара — добор


def test_dobor_ne_pozzhe_bara_16_00():
    """Бар с началом 16:00 — индекс 37 (09:50 + 10·37); добор на нём разрешён, на следующем (16:10) — нет."""
    for i, ozh in ((37, 2), (38, 1), (39, 1), (36, 2)):
        x = sd(H.den(n=40, **{f"b{i}": bar(l=L - 0.1)}), n=40)
        assert len(x) == ozh, i
    x = chist(sd(H.den(n=40, b37=bar(l=L - 0.1)), n=40))
    assert x[1][:2] == (6 * 40 + 37, L) and x[1][2] == 6 * 40 + 39                      # выход — закрытие последнего бара дня


def test_dobor_odin_na_sdelku():
    x = sd(H.den(b2=bar(l=L - 0.1), b3=bar(l=L - 5.0), b6=bar(l=L - 9.0)))
    assert len(x) == 2 and x[1][0] == H.BAR_D + 2


def test_l_i_cel_v_odnom_bare_dobora_net():
    assert len(sd(H.den(b3=bar(h=U + 0.1, l=L - 0.1)))) == 1 and chist(sd(H.den(b3=bar(h=U + 0.1, l=L - 0.1))))[0][2:4] == (H.BAR_D + 3, U)
    assert len(sd(H.den(b2=bar(h=U + 0.1), b3=bar(l=L - 0.1)))) == 1                    # цель раньше L — позиции уже нет
    x = chist(sd(H.den(b2=bar(l=L - 0.1), b3=bar(h=U + 0.1))))                           # L раньше цели — добор, оба выходят по цели
    assert x == [(H.BAR_D, PX, H.BAR_D + 3, U, 1), (H.BAR_D + 2, L, H.BAR_D + 3, U, 1, 0.3, True)]


def test_korotkaya_storona_zerkalno():
    d = H.den(kratko=True, b2=bar(o=VV, h=L_KR + 0.1, l=VV, c=VV))
    x = chist(H.sdelki(H.dni(d), H.pravila(DOB), 0))
    assert x == [(H.BAR_D, float(VV), H.BAR_D + 11, float(VV), -1), (H.BAR_D + 2, L_KR, H.BAR_D + 11, float(VV), -1, 0.3, True)]
    assert math.isclose(L_KR, VV + 0.5 * (VV - 101.0)) and L_KR > VV


def test_dobor_pri_s2():
    d = H.dni(H.den(b2=bar(l=L - 0.1)))
    x = H.sdelki(d, H.pravila(DOB, sid="S2"), 0)
    assert len(x) == 2 and x[0][:5] == H.sdelki(d, H.pravila(None, sid="S2"), 0)[0][:5] and x[1][6] is True


# ---- расчёт: доход, комиссия, экспозиция, исход дня --------------------------------------------------------------------------------------------------

def test_raschet_dobavlennoj_chasti_dohod_komissiya_ekspoziciya():
    pos, gro, kom, tr = H.raschet(H.dni(H.den(b2=bar(l=L - 0.1))), H.pravila(DOB))
    assert len(tr) == 1 and tr[0][0] == H.BAR_D                                         # сделка одна; бар входа — основной вход
    assert math.isclose(gro.sum(), 0.3 * math.log(PX / L), rel_tol=1e-12) and math.isclose(tr[0][2], gro.sum(), rel_tol=1e-12)
    assert math.isclose(kom.sum(), K.COMM * (2 + 2 * 0.3)) and math.isclose(tr[0][3], kom.sum())
    assert kom[H.BAR_D + 2] == pytest.approx(0.3 * K.COMM) and kom[H.BAR_D] == pytest.approx(K.COMM)
    assert pos[H.BAR_D:H.BAR_D + 2].tolist() == [1.0, 1.0] and np.allclose(pos[H.BAR_D + 2:H.BAR_D + 11], 1.3) and pos[H.BAR_D + 11] == 0.0


def test_raschet_dobor_s_ubytkom_dohod_s_vesom_dobora():
    """Закрытие дня 1,0 ниже входа: основная часть −ln(VN/(VN−1)), добавленная — 0,3 · ln((VN−1)/L)."""
    pr = VN - 1.0
    d = H.den(b2=bar(l=L - 0.1, c=VN), **{f"b{i}": bar(o=pr) for i in range(3, 12)})
    _, gro, _, tr = H.raschet(H.dni(d), H.pravila(DOB))
    ozh = math.log(pr / VN) + 0.3 * math.log(pr / L)
    assert math.isclose(gro.sum(), ozh, rel_tol=1e-9) and math.isclose(tr[0][2], ozh, rel_tol=1e-9)


def test_ishod_dnya_ves_posle_s_doborom():
    d = H.dni(H.den(b2=bar(l=L - 0.1)))
    p = H.pravila(DOB)
    ist = K.istochnik(d)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    sdel = H.sdelki(d, p, 0)
    ish = ves_dnya.ishody_po_dnyam({"AFLT": vh}, {"AFLT": sdel}, K.COMM)
    assert len(ish) == 1 and math.isclose(next(iter(ish.values())), 0.3 * math.log(PX / L) - K.COMM * 2.6, rel_tol=1e-12)
    bez = ves_dnya.ishody_po_dnyam({"AFLT": vh}, {"AFLT": sdel[:1]}, K.COMM)
    assert math.isclose(next(iter(bez.values())), -2 * K.COMM)                          # без добавленной части исход иной (контроль)


def test_chislo_sdelok_ne_menyaetsya():
    d = H.dni(H.den(b2=bar(l=L - 0.1)))
    assert len(H.raschet(d, H.pravila(DOB))[3]) == len(H.raschet(d, H.pravila())[3]) == 1


def test_bez_polya_zapis_i_raschet_prezhnie():
    d = H.dni(H.den(b2=bar(l=L - 0.1)))
    assert chist(H.sdelki(d, H.pravila(), 0)) == [(H.BAR_D, PX, H.BAR_D + 11, PX, 1)]
    assert vn.raschet(K.istochnik(d).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya"), H.sdelki(d, H.pravila(), 0), K.COMM)[3].shape == (1, 4)
