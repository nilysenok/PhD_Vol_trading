"""K61: общий счёт (`pokazateli_schet.barnye_ryady`) — те же сделки и ряды, что при прямом вызове блока (`razryv_otkr.baru`): число сделок, позиция, доход, комиссия, столбцы сделок;
`ves.mnozhitel` умножает поверх; `dobor` вес сделки (число сделок) не меняет, `tolpa` меняет только набор сделок людного дня; совместимость с базой AR01: `ves.posle` считает вес дня по исходам прошлых дней
(с добором), вес дня умножает и основную, и добавленную часть."""
import math

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k61 as H
from moex_volatility.kontr.pravila import pokazateli_schet as ps, razryv_otkr

PER = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))
B = H.BUMAGI
POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
DOB = {"shag": 0.5, "dolya": 0.3}
TRI = B[:3]


def obshchij(dni, p):
    return ps.barnye_ryady(T.istochnik(dni), "S1", p, (0, 1), PER, B, K.COMM, False, 0, PER.nachalo)


def pryamoj(dni, p):
    return H56.baru(dni, p, K.COMM)


def chislo(x, e):
    return sum(len(a) for t in B for a in x[3][e][t])


def rovno(a, b, mnozhitel=1.0):
    for e in (0, 1):
        for t in B:
            for i in range(3):
                assert np.allclose(a[i][e][t], mnozhitel * b[i][e][t], rtol=1e-12, atol=0)
            sa, sb = a[3][e][t][0], b[3][e][t][0]
            assert len(sa) == len(sb) and sa[:, :2].tolist() == sb[:, :2].tolist() and np.allclose(sa[:, 2:], mnozhitel * sb[:, 2:], rtol=1e-12, atol=0)


def mir_dobor(dnej=3, a=0.5):
    """3 бумаги: `dnej` дней подряд с длинной сделкой (`L`, результат −2 · комиссия); в последнем дне бар 3 касается уровня добора (shag a): low ниже L на 0,01."""
    dd = H56.seriya({t: ["L"] * dnej for t in TRI})
    for t in TRI:
        o, cp = dd[t][-1][0][0], dd[t][-2][-1][3]
        L = o - a * (cp - o)
        dd[t][-1][3] = (o, o, L - 0.01, o)
    return dd


def uroven(dd, t, a=0.5):
    o, cp = dd[t][-1][0][0], dd[t][-2][-1][3]
    return o - a * (cp - o)


@pytest.mark.parametrize("m", [1.0, 1.8])
def test_obshchij_schet_dobor_raven_pryamomu_vyzovu(m):
    dd = mir_dobor()
    p = H56.p_ves({"mnozhitel": m}, maks_signalov=5, dobor=DOB) if m > 1 else T.pravila(maks_signalov=5, dobor=DOB)
    a, b = obshchij(dd, p), pryamoj(dd, p)
    rovno(a, b, m)
    bez = pryamoj(dd, T.pravila(maks_signalov=5))
    assert chislo(a, 0) == chislo(b, 0) == chislo(bez, 0) == 9 and chislo(a, 1) == chislo(b, 1) == 9      # число сделок не меняется
    assert not np.allclose(b[0][0]["AFLT"], bez[0][0]["AFLT"]) and b[0][0]["AFLT"].max() == pytest.approx(1.3)       # контроль: позиция с добором


@pytest.mark.parametrize("m", [1.0, 1.8])
def test_obshchij_schet_tolpa_raven_pryamomu_vyzovu(m):
    dd = H.mir(H.tikery_po_z([3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2]))
    p = T.pravila(pr_kw={"ves": {"mnozhitel": m}} if m > 1 else None, maks_signalov=5, tolpa={"brat": 2})
    a, b = obshchij(dd, p), pryamoj(dd, p)
    rovno(a, b, m)
    assert chislo(a, 0) == chislo(b, 0) == 2 and chislo(pryamoj(dd, T.pravila(maks_signalov=5)), 0) == 0


@pytest.mark.parametrize("e", [0, 1])
def test_ves_posle_umnozhaet_osnovnuyu_i_dobavlennuyu_chasti(e):
    dd = mir_dobor()
    p = H56.p_ves({"mnozhitel": 2.0, "posle": POSLE}, maks_signalov=5, dobor=DOB)
    x = obshchij(dd, p)
    assert chislo(pryamoj(dd, p), e) == chislo(x, e) == 9
    for t in TRI:
        pos, gro, kom, (tr,) = x[0][e][t], x[1][e][t], x[2][e][t], x[3][e][t]
        k0 = K.NB * 26
        assert len(tr) == 3 and tr[2][0] == k0 + e                                    # бар входа третьей сделки — основной вход
        assert pos[k0 + e:k0 + 3].tolist() == [1.0] * (3 - e)                          # вес 0,5 · mnozhitel 2 = 1 до добора
        assert np.allclose(pos[k0 + 3:k0 + 11], 1.3)                                    # с бара добора: 1 · (1 + 0,3)
        L = uroven(dd, t)
        assert math.isclose(tr[2][2], 1.0 * 0.3 * math.log(dd[t][-1][0][0] / L), rel_tol=1e-9)
        assert math.isclose(tr[2][3], 1.0 * K.COMM * (2 + 2 * 0.3), rel_tol=1e-12)     # вес 1,0 = 2 · 0,5
        assert math.isclose(tr[0][3], 2.0 * K.COMM * 2, rel_tol=1e-12)                 # первый день вес 1 · mnozhitel 2: комиссия входа и выхода


def test_ves_posle_ishod_dnya_s_doborom_menyaet_ves_sleduyushchego_dnya():
    """Дни 1, 2 — убыток −2 · комиссия; в дне 3 основная часть в минус (закрытие чуть ниже входа), добавленная — в плюс: исход дня с добором > 0 — вес дня 4 равен 1;
    без добора исход дня 3 < 0 (два убыточных дня подряд) — вес дня 4 равен 0,5."""
    dd = H56.seriya({t: ["L"] * 4 for t in TRI})
    for t in TRI:
        o, cp = dd[t][-2][0][0], dd[t][-3][-1][3]
        G = cp - o
        L, c = o - 0.5 * G, o - 0.05 * G
        dd[t][-2] = [(o, o, o, o)] * 3 + [(o, o, L - 0.01, c)] + [(c, c, c, c)] * 8
    ves = {"mnozhitel": 2.0, "posle": POSLE}
    s = obshchij(dd, H56.p_ves(ves, maks_signalov=5, dobor=DOB))
    bez = obshchij(dd, H56.p_ves(ves, maks_signalov=5))
    for t in TRI:
        a, b = s[3][0][t][0], bez[3][0][t][0]
        assert len(a) == len(b) == 4
        assert math.isclose(a[3][3], 2.0 * K.COMM * 2 * 1.0, rel_tol=1e-12)           # день 4 при добре: вес 1 · mnozhitel 2
        assert math.isclose(b[3][3], 2.0 * K.COMM * 2 * 0.5, rel_tol=1e-12)           # без добора: вес 0,5
        assert math.isclose(a[2][3], 2.0 * 0.5 * K.COMM * 2.6, rel_tol=1e-12)         # день 3 (вес 0,5): комиссия с добавленной частью
