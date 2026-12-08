"""K59: общий счёт (`pokazateli_schet.barnye_ryady`) — те же сделки и ряды, что при прямом вызове блока (`razryv_otkr.baru`): число сделок, позиция, доход, комиссия, столбцы сделок;
`ves.mnozhitel` умножает поверх (тормоз считает ряд с ним); `otrasl_odin`, `vchera_obem` вес не меняют."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k59 as H
from moex_volatility.kontr.pravila import pokazateli_schet as ps, razryv_otkr

B = H.BUMAGI
PER = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))


def obshchij(dni, p, obem=None):
    return ps.barnye_ryady(T.istochnik(dni, obem), "S1", p, (0, 1), PER, B, H.COMM, False, 0, PER.nachalo)


def _baru17(dni, p, obem):
    """Прямой вызов блока по 17 бумагам (комиссия `H.COMM`, источник с объёмами obem)."""
    ist = T.istochnik(dni, obem)
    n = max(ist.ryad("10m", "osnovnaya", t, False, "osnovnaya").n for t in B)
    return razryv_otkr.baru(ist, "S1", p, (0, 1), B, H.COMM, 0, False, "osnovnaya", {t: (0, n) for t in B})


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
def test_tormoz_obshchij_schet_raven_pryamomu_vyzovu(m):
    dni = H56.seriya(H.plan_n(["L", "L", "W", "L", "L", "L", "W", "L"]))
    p = H56.p_ves(H.ves_t(0.15, 0.5, m), maks_signalov=5)
    a, b = obshchij(dni, p), H.baru(dni, p)
    assert chislo(a, 0) == chislo(b, 0) == 40 and chislo(a, 1) == chislo(b, 1) == 40
    rovno(a, b, m)
    w = H.vesa(b, 0, "AFLT")
    assert 0.5 in w and 1.0 in w                                                       # контроль: тормоз сработал


def test_tormoz_menyaet_dohod_no_ne_chislo_sdelok():
    dni = H56.seriya(H.plan_n(["L", "L", "W", "L", "L", "L", "W", "L"]))
    s = obshchij(dni, H56.p_ves(H.ves_t(0.15, 0.5), maks_signalov=5))
    bez = obshchij(dni, T.pravila(maks_signalov=5))
    assert chislo(s, 0) == chislo(bez, 0) and not np.allclose(s[1][0]["AFLT"], bez[1][0]["AFLT"])


@pytest.mark.parametrize("pole,ozhidaemoe", [({"otrasl_odin": {"gruppy": "otrasli", "porog": 1.0, "rezhim": "odin"}}, 2), ({"otrasl_odin": {"gruppy": "otrasli", "porog": 1.0, "rezhim": "vmeste"}}, 2)])
def test_otrasl_odin_obshchij_schet_raven_pryamomu_vyzovu(pole, ozhidaemoe):
    dni = T.dni17({"LKOH": -3.0, "NVTK": -3.0, "SBER": -3.0, "AFLT": -3.0})
    p = T.pravila(**pole)
    a, b = obshchij(dni, p), _baru17(dni, p, None)
    assert chislo(a, 0) == chislo(b, 0) == ozhidaemoe and chislo(a, 1) == chislo(b, 1) == ozhidaemoe
    rovno(a, b)


@pytest.mark.parametrize("m", [1.0, 2.0])
def test_vchera_obem_obshchij_schet_raven_pryamomu_vyzovu_s_mnozhitelem(m):
    dni = T.dni17({"AFLT": -3.0, "LKOH": -3.0})
    obem = lambda t, i, b: float(10 + i) if i < 23 else (34.0 if t == "AFLT" else 33.0)             # ρ: AFLT 1,511, LKOH 1,467
    p = T.pravila(pr_kw={"ves": {"mnozhitel": m}} if m > 1 else None, maks_signalov=5, vchera_obem={"okno": 20, "maks": 1.5})
    a, b = obshchij(dni, p, obem), _baru17(dni, p, obem)
    assert chislo(a, 0) == chislo(b, 0) == 1 and chislo(a, 1) == chislo(b, 1) == 1 and len(b[3][0]["LKOH"][0]) == 1
    rovno(a, b, m)
