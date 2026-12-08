"""K51: `ves.storony` — размер покупки × `dlinnye`, продажи × `korotkie`: позиция, доход, комиссия, столбцы дохода и комиссии сделок; вместе с `ves.mnozhitel` — произведение;
у 17 бумаг размер зависит от стороны каждой сделки. Известные ответы: доход и комиссия базы (`storony = null`) × размер стороны."""
import math

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k50 as T50
import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import pokazateli_schet as ps

PER = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))
VN, VV = T50.VN, T50.T.VVERH
DLINNAYA = T50.dd_(T50.den(VN, b1=(VN, 99.0, VN, VN)))                                   # вход 72 по VN, цель U = 98,5…: бар 73 high 99 — выход по цели
KOROTKAYA = T50.dd_(T50.den(VV, b0=(VV,) * 4, b1=(VV, VV, 103.0, VV)))
ST = {"dlinnye": 0.5, "korotkie": 1.5}


def ryady(dd, p):
    return ps.barnye_ryady(T50.T.ist(dd), "S1", p, (0, 1), PER, ("AFLT",), K.COMM, False, 0, PER.nachalo)


def p_(storony=None, m=None):
    ves = {k: v for k, v in (("mnozhitel", m), ("storony", storony)) if v is not None}
    return T50.T.pravila(pr_kw={"ves": ves} if ves else None)


@pytest.mark.parametrize("m", [None, 1.7, 2.2])
@pytest.mark.parametrize("dd,a", [(DLINNAYA, ST["dlinnye"]), (KOROTKAYA, ST["korotkie"])], ids=["pokupka", "prodazha"])
def test_razmer_storony_umnozhaet_poziciyu_dohod_komissiyu_i_stolbcy_sdelki(dd, a, m):
    base, x = ryady(dd, p_(m=m)), ryady(dd, p_(ST, m))                    # база уже умножена на mnozhitel (m), вариант — на m · a
    for e in (0, 1):
        sb, sx = base[3][e]["AFLT"][0], x[3][e]["AFLT"][0]
        assert len(sb) == 1 and sb[0, 2] != 0 and sb[0, 3] > 0
        assert sx[:, :2].tolist() == sb[:, :2].tolist() and np.allclose(sx[:, 2:], a * sb[:, 2:], rtol=1e-12, atol=0)
        for i, (u, w) in enumerate(zip(base[:3], x[:3])):
            assert (i == 0 and e == 1) or np.abs(u[e]["AFLT"]).sum() > 0         # при e = 1 вход и выход в одном баре: позиция на конец бара нулевая
            assert np.allclose(w[e]["AFLT"], a * u[e]["AFLT"], rtol=1e-12, atol=0)
    assert x[0][0]["AFLT"].max() == pytest.approx(a * (m or 1.0)) or x[0][0]["AFLT"].min() == pytest.approx(-a * (m or 1.0))


def test_pozitsiya_pokupki_i_prodazhi_ravna_razmeru_storony():
    pl, pk = ryady(DLINNAYA, p_(ST))[0][0]["AFLT"], ryady(KOROTKAYA, p_(ST))[0][0]["AFLT"]
    assert pl.max() == ST["dlinnye"] and pk.min() == -ST["korotkie"]


def test_komissiya_vhoda_i_vyhoda_v_razmer_raz():
    sd = ryady(DLINNAYA, p_(ST))[3][0]["AFLT"][0]
    assert sd[0, 3] == pytest.approx(2 * ST["dlinnye"] * K.COMM)
    assert ryady(DLINNAYA, p_(ST))[1][0]["AFLT"].sum() == pytest.approx(ST["dlinnye"] * math.log(T50.UD / VN), rel=1e-12)


def test_17_bumag_razmer_zavisit_ot_storony_kazhdoj_sdelki():
    dni = T.dni17({"AFLT": -3.0, "ALRS": -3.0, "HYDR": 3.0, "IRAO": 3.0})
    ref = T.baru17(T.istochnik(dni), T.pravila(maks_signalov=5))
    x = T.baru17(T.istochnik(dni), T.pravila(maks_signalov=5, pr_kw={"ves": {"storony": ST}}))
    assert T.torg17(ref) == T.torg17(x) == {"AFLT": 1.0, "ALRS": 1.0, "HYDR": -1.0, "IRAO": -1.0}
    for t, a in (("AFLT", ST["dlinnye"]), ("ALRS", ST["dlinnye"]), ("HYDR", ST["korotkie"]), ("IRAO", ST["korotkie"])):
        for e in (0, 1):
            assert np.allclose(x[3][e][t][0][:, 2:], a * ref[3][e][t][0][:, 2:], rtol=1e-12, atol=0)
            assert np.allclose(x[2][e][t], a * ref[2][e][t], rtol=1e-12, atol=0) and ref[2][e][t].sum() > 0


def test_razmery_1_i_1_ne_menyayut_rezultat_pobajtno():
    dni = T.dni17({"AFLT": -3.0, "HYDR": 3.0})
    a = T.baru17(T.istochnik(dni), T.pravila(maks_signalov=5))
    b = T.baru17(T.istochnik(dni), T.pravila(maks_signalov=5, pr_kw={"ves": {"storony": {"dlinnye": 1.0, "korotkie": 1.0}}}))
    for e in (0, 1):
        assert all(np.array_equal(a[i][e][t], b[i][e][t]) for i in range(3) for t in ("AFLT", "HYDR"))


def test_zagruzka_zapisi_i_granica_17():
    assert p_(ST).ves.storony.korotkie == 1.5 and p_(ST).ves.mnozhitel == 1.0
    assert T50.T.pravila(pr_kw={"ves": {"mnozhitel": 2.2, "storony": {"dlinnye": 0.5, "korotkie": 1.5}}}).ves.mnozhitel == 2.2      # 2,2 · 1,5 · 5 = 16,5 ≤ 17
