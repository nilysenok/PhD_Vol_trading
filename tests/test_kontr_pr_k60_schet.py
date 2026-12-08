"""K60: общий счёт (`pokazateli_schet.barnye_ryady`) — те же сделки и ряды, что при прямом вызове блока (`razryv_otkr.baru`): число сделок, позиция, доход, комиссия, столбцы сделок;
`ves.mnozhitel` умножает поверх; `sklonnost`, `bez_bumag`, `filtr_korotkih` вес не меняют."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k51 as T
import kontr_pr_k60 as H
from moex_volatility.kontr.pravila import pokazateli_schet as ps, razryv_otkr

PER = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))
B = T.BUMAGI


def dni17_sk(k):
    """17 бумаг: AFLT, LKOH, SBER — ряд с ρ = k-знака и разрыв вниз в день D; у остальных нет сигнала (плоская история)."""
    dni = T.dni17()
    d = H.dni_gv(*H.seriya_gv(24, k=k, amp=3.0))[0]
    return {**dni, **{t: d for t in H.Z17}}


def obshchij(dni, p):
    return ps.barnye_ryady(T.istochnik(dni), "S1", p, (0, 1), PER, B, H.K.COMM, False, 0, PER.nachalo)


def pryamoj(dni, p):
    ist = T.istochnik(dni)
    n = max(ist.ryad("10m", "osnovnaya", t, False, "osnovnaya").n for t in B)
    return razryv_otkr.baru(ist, "S1", p, (0, 1), B, H.K.COMM, 0, False, "osnovnaya", {t: (0, n) for t in B})


def chislo(x, e):
    return sum(len(a) for t in B for a in x[3][e][t])


def rovno(a, b, mnozhitel=1.0):
    for e in (0, 1):
        for t in B:
            for i in range(3):
                assert np.allclose(a[i][e][t], mnozhitel * b[i][e][t], rtol=1e-12, atol=0)
            sa, sb = a[3][e][t][0], b[3][e][t][0]
            assert len(sa) == len(sb) and sa[:, :2].tolist() == sb[:, :2].tolist() and np.allclose(sa[:, 2:], mnozhitel * sb[:, 2:], rtol=1e-12, atol=0)


@pytest.mark.parametrize("m", [1.0, 1.8])
@pytest.mark.parametrize("pole,k,ozh", [({"sklonnost": {"okno": 20, "maks": 0.0}}, -0.7, True), ({"sklonnost": {"okno": 20, "maks": 0.0}}, 0.7, False),
                                        ({"bez_bumag": ["AFLT"]}, -0.7, True), ({"filtr_korotkih": {"vid": "trend", "okno": 5, "znak": "nizhe"}}, -0.7, True)])
def test_obshchij_schet_raven_pryamomu_vyzovu(pole, k, ozh, m):
    dni = dni17_sk(k)
    p = T.pravila(pr_kw={"ves": {"mnozhitel": m}} if m > 1 else None, maks_signalov=5, **pole)
    a, b = obshchij(dni, p), pryamoj(dni, p)
    rovno(a, b, m)
    assert chislo(a, 0) == chislo(b, 0) and chislo(a, 1) == chislo(b, 1) and (chislo(b, 0) > 0) is ozh
    assert chislo(pryamoj(dni, T.pravila(maks_signalov=5)), 0) > 0                  # контроль: без поля сделки есть


def test_bez_bumag_obshchij_schet_snimaet_ispolnennye_sdelki():
    dni = dni17_sk(-0.7)
    bez = pryamoj(dni, T.pravila(maks_signalov=5))
    s = pryamoj(dni, T.pravila(maks_signalov=5, bez_bumag=["AFLT"]))
    assert chislo(bez, 0) - chislo(s, 0) == len(bez[3][0]["AFLT"][0]) > 0 and len(s[3][0]["AFLT"][0]) == 0
    assert chislo(obshchij(dni, T.pravila(maks_signalov=5, bez_bumag=["AFLT"])), 0) == chislo(s, 0)
