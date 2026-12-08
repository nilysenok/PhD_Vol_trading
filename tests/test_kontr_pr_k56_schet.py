"""K56: общий счёт (`pokazateli_schet.barnye_ryady`) — те же сделки и ряды, что при прямом вызове блока (`razryv_otkr.baru`): число сделок, позиция, доход, комиссия, столбцы сделок;
показатели, зависящие от веса, считаются прежним кодом веса по сделкам (`ves.mnozhitel` умножает поверх веса `ves.posle` и частей `cel2`)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k51 as T
import kontr_pr_k56 as H
import test_kontr_pr_k56_na_den as TN
from moex_volatility.kontr.pravila import pokazateli_schet as ps

PER = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))
POSLE = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}


def obshchij(dni, p):
    return ps.barnye_ryady(T.istochnik(dni), "S1", p, (0, 1), PER, H.BUMAGI, K.COMM, False, 0, PER.nachalo)


def chislo(x, e):
    return sum(len(a) for t in H.BUMAGI for a in x[3][e][t])


def rovno(a, b, mnozhitel=1.0):
    for e in (0, 1):
        for t in H.BUMAGI:
            for i in range(3):
                assert np.allclose(a[i][e][t], mnozhitel * b[i][e][t], rtol=1e-12, atol=0)
            sa, sb = a[3][e][t][0], b[3][e][t][0]
            assert len(sa) == len(sb) and sa[:, :2].tolist() == sb[:, :2].tolist() and np.allclose(sa[:, 2:], mnozhitel * sb[:, 2:], rtol=1e-12, atol=0)


def test_na_den_obshchij_schet_raven_pryamomu_vyzovu_bloka():
    dni, p = H.seriya(TN.plan_n("W")), H.p_ves(TN.NA)
    a, b = obshchij(dni, p), H.baru(dni, p)
    assert chislo(a, 0) == chislo(b, 0) == 15 and chislo(a, 1) == chislo(b, 1) == 15
    rovno(a, b)


@pytest.mark.parametrize("m", [1.0, 2.0])
def test_posle_obshchij_schet_raven_pryamomu_vyzovu_s_mnozhitelem(m):
    dni = H.seriya({"AFLT": ["L", "L", "W", "L"], "ALRS": ["L", None, "W", "W"]})
    p = H.p_ves({"mnozhitel": m, "posle": POSLE}, maks_signalov=5)
    prjamoj = H.baru(dni, H.p_ves({"mnozhitel": 1.0, "posle": POSLE}, maks_signalov=5))
    a = obshchij(dni, p)
    assert chislo(a, 0) == chislo(prjamoj, 0) == 7 and chislo(a, 1) == chislo(prjamoj, 1) == 7
    rovno(a, prjamoj, m)
    assert H.vesa(prjamoj, 0, "AFLT") == [1.0, 0.5, 0.5, 1.0]                                      # день 0 — убыток, день 1 — убыток (сумма по двум бумагам), день 2 — прибыль


@pytest.mark.parametrize("m", [1.0, 2.5])
def test_cel2_obshchij_schet_raven_pryamomu_vyzovu_s_mnozhitelem(m):
    dni = H.seriya({"AFLT": ["W", "L", "W"], "ALRS": ["W", None, "L"]})
    kw = dict(cel2={"dolya": 0.5, "cel": 1.0}, maks_signalov=5)
    a = obshchij(dni, H.p_ves({"mnozhitel": m}, **kw)) if m > 1 else obshchij(dni, T.pravila(**kw))
    prjamoj = H.baru(dni, T.pravila(**kw))
    base = H.baru(dni, T.pravila(maks_signalov=5))
    assert chislo(a, 0) == chislo(prjamoj, 0) == chislo(base, 0) == 5 and chislo(a, 1) == chislo(base, 1) == 5       # сделок столько же, сколько без cel2
    rovno(a, prjamoj, m)
