"""K54b: блоки `polosa_chas`, `polosa_den` через общий счёт (`schitat_variant`) — известные ответы на синтетике: сделки, доход, комиссия, экспозиция по дням, дивиденд дневной сделки через отсечку,
`ves` рядом с блоком, оба исполнения; прежние блоки не затронуты. Сети и настоящих данных нет."""
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k54 as T
import kontr_pr_k54b as B
from moex_volatility.kontr.pravila import ves
from test_kontr_pr_k54_chas import D0, dolgaya
from test_kontr_pr_k54_den import DL

COMM = K.COMM


def strogi(rez, e, sid="S2"):
    r = getattr(rez[e], sid)
    return r.sdelki, r.ryady["AFLT"]


def test_chas_obshchij_schet_daet_sdelku_bloka():
    ist = T.istochnik([D0, dolgaya()])
    rez = B.schet(B.var_chas(), ist)
    for e, ie in ((0, 91), (1, 92)):
        sd, ry = strogi(rez, e)
        assert sd.shape == (1, 4) and sd[0, 0] == ie and sd[0, 1] == 1.0
        assert math.isclose(sd[0, 2], math.log(95.2 / 90.0), rel_tol=1e-9) and math.isclose(sd[0, 3], 2 * COMM, rel_tol=1e-12)
        assert math.isclose(ry["net"].sum(), sd[0, 2] - sd[0, 3], rel_tol=1e-9)
        assert math.isclose(ry["poz"][1], (3 if e == 0 else 2) / 55, rel_tol=1e-12) and ry["poz"][0] == 0.0       # внутридневная: ночью позиции нет


@pytest.mark.parametrize("e,ie,pe", [(0, 83, 90.0), (1, 84, 95.0)])
def test_den_dnevnaya_sdelka_cherez_otsechku_dividenda_i_ekspoziciya_tryoh_dnej(e, ie, pe):
    sob = K.vyplaty((7, 3.0))
    ist = K.istochnik([K.pl(c) for c in DL], sob)
    rez = B.schet(B.var_den(dividendy=True), ist)
    sd, ry = strogi(rez, e)
    vh = ist.ryad("10m", "osnovnaya", "AFLT", True, "osnovnaya")
    dv = float(vh.dv[ie + 1:108].sum())          # выход — закрытие дня 8 (бар 107): с поправкой на дивиденд средняя m(8) = 95,1 < C(8) = 96 (без поправки m = 97,4 — выхода не было бы до дня 9)
    assert dv != 0.0 and float(vh.dv[:ie + 1].sum()) == 0.0                                  # отсечка внутри удержания, до входа дивидендов нет
    assert sd.shape == (1, 4) and sd[0, 0] == ie
    pe, px = (vh.c[ie] if e == 0 else vh.o[ie]), vh.c[107]                                  # цены ряда варианта (при дивидендах скорректированы назад)
    assert math.isclose(sd[0, 2], math.log(px / pe) + dv, rel_tol=1e-9) and math.isclose(sd[0, 3], 2 * COMM, rel_tol=1e-12)
    assert math.isclose(ry["net"].sum(), sd[0, 2] - sd[0, 3], rel_tol=1e-9)
    ozhid = [0.0] * 6 + ([1 / 12, 1.0, 11 / 12] if e == 0 else [0.0, 1.0, 11 / 12]) + [0.0] * 3      # сделка трёх дней 6, 7, 8: день 6 — один бар (вход по закрытию); день 7 — целиком; день 8 — до бара выхода    assert np.allclose(ry["poz"], ozhid, atol=1e-12)


def test_den_bez_dividendov_dohod_bez_dv():
    rez = B.schet(B.var_den(dividendy=False), K.istochnik([K.pl(c) for c in DL], K.vyplaty((7, 3.0))))
    assert math.isclose(strogi(rez, 0)[0][0, 2], math.log(97.0 / 90.0), rel_tol=1e-9)


def test_ispolneniya_zakrytie_t_i_sleduyushchij_bar_raznye():
    rez = B.schet(B.var_den(), K.istochnik([K.pl(c) for c in DL]))
    a, b = strogi(rez, 0)[0], strogi(rez, 1)[0]
    assert (a[0, 0], b[0, 0]) == (83, 84) and not math.isclose(a[0, 2], b[0, 2])


def test_ves_ryadom_s_blokom_umnozhaet_ekspoziciyu_i_dohod():
    ist = K.istochnik([K.pl(c) for c in DL])
    odin = B.schet(B.var_den(), ist)
    kw = {"ves": {"mnozhitel": 2.0}}
    dva = B.schet(T.variant_("polosa_den", T.blok_den(okno=5, kd=2.0, dnej=5, maks=3), pr_kw=kw), ist)
    a, b = strogi(odin, 0), strogi(dva, 0)
    assert math.isclose(b[0][0, 2], 2 * a[0][0, 2], rel_tol=1e-12) and np.allclose(b[1]["poz"], 2 * a[1]["poz"])
    assert ves.maks_signalov(dva_pravila(2)) == 3 and ves.maks_signalov(dva_pravila(1)) is None


def dva_pravila(sid):
    return getattr(T.variant_("polosa_chas", T.blok_chas(maks=3) if sid == 2 else T.blok_chas()), "S2")


def test_pustaya_lenta_bez_signalov():
    ist = K.istochnik([K.pl(c) for c in (100, 101, 100, 101, 100, 101, 100)])
    rez = B.schet(B.var_den(), ist)
    assert len(rez[0].S1.sdelki) == 0 and len(rez[1].S2.sdelki) == 0
