"""K50: `razryv_otkr.vtoroj_den` вместе с `ves.mnozhitel` (варианты AL02, AL03): размер сделки второго дня умножается на `mnozhitel` — позиция, доход, комиссия и столбцы дохода и комиссии сделки
(как у сделки блока); загрузка допускает `ves.mnozhitel` 1,7 / 1,55 и 2,2 / 1,8 при `maks_signalov` 5 (произведение ≤ 17). Проход — общий вход движка `pokazateli_schet.barnye_ryady` (там же `ves.umnozhit`)."""
import math

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k50 as T
from moex_volatility.kontr.pravila import pokazateli_schet as ps

PER = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))
VN = T.VN


def ryady(p):
    """Блок: 72…83 (плоский день, закрытие VN ниже цели); второй день: 84…95, вход 97,0, закрытие 98,0 (ниже цели U = 98,54)."""
    dd = T.T.dni(T.T.pl(97.0, b11=(97.0, 98.0, 97.0, 98.0)))
    return ps.barnye_ryady(T.T.ist(dd), "S1", p, (0, 1), PER, ("AFLT",), K.COMM, False, 0, PER.nachalo)


@pytest.mark.parametrize("m", [1.55, 1.7, 1.8, 2.2])
@pytest.mark.parametrize("vid", ["dobavit", "tolko"])
def test_razmer_sdelki_vtorogo_dnya_umnozhaetsya_na_mnozhitel(m, vid):
    p0 = T.T.pravila(vtoroj_den=vid)
    p1 = T.T.pravila(vtoroj_den=vid, pr_kw={"ves": {"mnozhitel": m}})
    x0, x1 = ryady(p0), ryady(p1)
    for e in (0, 1):
        a, b = x0[3][e]["AFLT"][0], x1[3][e]["AFLT"][0]
        assert a.shape == b.shape and len(a) == (2 if vid == "dobavit" else 1)
        assert b[:, :2].tolist() == a[:, :2].tolist() and np.allclose(b[:, 2:], m * a[:, 2:], rtol=1e-12, atol=0)
        for u, w in zip(x0[:3], x1[:3]):
            assert np.allclose(w[e]["AFLT"], m * u[e]["AFLT"], rtol=1e-12, atol=0)
    pos = x1[0][0]["AFLT"]
    assert (pos[84:95] == m).all() and (pos[72:83] == (m if vid == "dobavit" else 0.0)).all()          # сделка второго дня — размером m


def test_dohod_i_komissiya_vtoroj_sdelki_v_m_raz():
    m = 1.7
    p1 = T.T.pravila(vtoroj_den="tolko", pr_kw={"ves": {"mnozhitel": m}})
    a = ryady(p1)[3][0]["AFLT"][0]
    (kom,) = a[:, 3].tolist()
    assert kom == pytest.approx(2 * m * K.COMM) and a[0, 0] == 84.0
    assert ryady(p1)[1][0]["AFLT"].sum() == pytest.approx(m * math.log(98.0 / 97.0))                  # доход второго дня до комиссии × m


def test_zagruzka_al02_al03():
    for m1, m2 in ((1.7, 1.55), (2.2, 1.8)):
        for m in (m1, m2):
            p = T.T.pravila(vtoroj_den="dobavit", porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, pr_kw={"ves": {"mnozhitel": m}})
            assert p.ves.mnozhitel == m and p.razryv_otkr.vtoroj_den == "dobavit" and p.razryv_otkr.maks_signalov == 5
