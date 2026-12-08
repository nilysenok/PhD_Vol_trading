"""K47: `razryv_otkr.pereryv`, `razryv_otkr.bez_otsechki` и `napravleniya = korotkie` на синтетике с известным ответом (см. `kontr_pr_k47.py`).
Даты: по умолчанию дни 0…5 — понедельник…пятница и понедельник (перерыв перед днём 5), день D = 6 — вторник (без перерыва); `PEREKHOD` — D после пятницы; `PRAZDNIK` — D через день (праздник посреди недели)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k47 as T
from moex_volatility.kontr.pravila import kalendar as kl, razryv_otkr, vnutridnevnye as vn

OBYCHNYE = list(K.daty(7))
PEREKHOD = list(pd.bdate_range("2015-01-02", periods=7))              # день 6 — понедельник после пятницы
PRAZDNIK = OBYCHNYE[:6] + [pd.Timestamp("2015-01-14")]               # вторник 13-го — праздник: D — среда


def ist(datas=None, den=None, sob=None):
    return T.ist_datami(T.T42.dni(den or T.dl()), datas, sob)


def mask(datas, **kw):
    s = ist(datas)
    vh = T.ryad(s)
    return kl.maska(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr(**kw))


def torguet(datas, pereryv=None, **kw):
    return bool(T.sdelki(ist(datas), T.pravila(pereryv=pereryv, **kw), 0))


def test_pereryv_chislo_dnej_mezhdu_torgovymi_dnyami_bumagi():
    vh = T.ryad(ist(OBYCHNYE))
    assert list(kl.pereryv(vh, vn.Dni(vh))) == [False] * 5 + [True, False]       # пятница → понедельник — перерыв (3 дня)
    vh = T.ryad(ist(PRAZDNIK))
    assert list(kl.pereryv(vh, vn.Dni(vh))) == [False] * 5 + [True, True]        # вторник → четверг: 2 дня — перерыв
    vh = T.ryad(ist(PEREKHOD))
    assert list(kl.pereryv(vh, vn.Dni(vh))) == [False, True, False, False, False, False, True]


@pytest.mark.parametrize("datas,bez,tolko", [(OBYCHNYE, True, False), (PEREKHOD, False, True), (PRAZDNIK, False, True)])
def test_pereryv_bez_i_tolko_otbirayut_sdelki(datas, bez, tolko):
    assert torguet(datas, "bez") is bez and torguet(datas, "tolko") is tolko and torguet(datas, None) is True


def test_pereryv_mask_po_znacheniyu():
    assert list(mask(OBYCHNYE, pereryv="bez")) == [True] * 5 + [False, True] and list(mask(OBYCHNYE, pereryv="tolko")) == [False] * 5 + [True, False]
    assert mask(OBYCHNYE).all()


def test_bez_otsechki_isklyuchaet_tolko_den_otsechki():
    p0, p1 = T.pravila(bez_otsechki=None, var_kw={"dividendy": True}), T.pravila(bez_otsechki=True, var_kw={"dividendy": True})
    for last_cum, ozhid in ((5, False), (4, True), (3, True)):                  # отсечка — день после последнего дня с дивидендом: D = 6 только при last_cum = 5
        s = ist(sob=K.vyplaty((last_cum, 1.0)))
        assert bool(T.sdelki(s, p0, 0, div=True)) is True
        assert bool(T.sdelki(s, p1, 0, div=True)) is ozhid, last_cum
    assert T.sdelki(ist(sob={}), p1, 0, div=True)                              # без выплат у бумаги — сделка есть


def test_bez_otsechki_mask_i_bar_otsechki_k16():
    s = ist(sob=K.vyplaty((5, 1.0)))
    vh = T.ryad(s, div=True)
    d = vn.Dni(vh)
    assert list(kl.otsechka(vh, d)) == [False] * 6 + [True] and vh.dv[T.D0] != 0.0       # бар отсечки K16 — первый бар дня D
    assert not kl.otsechka(T.ryad(ist()), vn.Dni(T.ryad(ist()))).any()


def test_pereryv_i_otsechka_vmeste_i_nezavisimo():
    vk = {"dividendy": True}
    s = ist(PEREKHOD, sob=K.vyplaty((5, 1.0), start="2015-01-02"))              # D = 6: и после перерыва, и день отсечки
    assert T.sdelki(s, T.pravila(pereryv="tolko", var_kw=vk), 0, div=True)
    assert not T.sdelki(s, T.pravila(pereryv="tolko", bez_otsechki=True, var_kw=vk), 0, div=True)    # отсечка исключает
    assert not T.sdelki(s, T.pravila(pereryv="bez", var_kw=vk), 0, div=True)                         # перерыв исключает
    s = ist(PEREKHOD, sob=K.vyplaty((4, 1.0), start="2015-01-02"))              # отсечка — день 5, D = 6 после перерыва
    assert T.sdelki(s, T.pravila(pereryv="tolko", bez_otsechki=True, var_kw=vk), 0, div=True)


@pytest.mark.parametrize("napr,dl_,kr_", [("obe", True, True), ("dlinnye", True, False), ("korotkie", False, True)])
def test_napravleniya_blok_uchityvaet_storonu(napr, dl_, kr_):
    p = T.pravila(napr=napr)
    assert bool(T.sd_den(T.dl(), p, 0)) is dl_ and bool(T.sd_den(T.kr(), p, 0)) is kr_
    assert bool(T.sd_den(T.dl(), p, 1)) is dl_ and bool(T.sd_den(T.kr(), p, 1)) is kr_


def test_napravleniya_korotkie_schet_maks_signalov_tolko_dopushchennoj_storony():
    s = T.T42.ist_dvuh(T.dl(), T.kr())                                          # AFLT — длинная, ALRS — короткая
    for napr, chislo in (("korotkie", 1), ("dlinnye", 1), ("obe", 2)):
        p = T.pravila(napr=napr, maks_signalov=1)
        assert sum(razryv_otkr.chislo_signalov(s, p, False, "osnovnaya", None).values()) == chislo
    pk = T.pravila(napr="korotkie", maks_signalov=1)
    ch = razryv_otkr.chislo_signalov(s, pk, False, "osnovnaya", None)
    assert T.sdelki(s, pk, 0, chislo=ch, tiker="ALRS") and not T.sdelki(s, pk, 0, chislo=ch, tiker="AFLT")
    po = T.pravila(napr="obe", maks_signalov=1)
    ch = razryv_otkr.chislo_signalov(s, po, False, "osnovnaya", None)
    assert not T.sdelki(s, po, 0, chislo=ch, tiker="ALRS") and not T.sdelki(s, po, 0, chislo=ch, tiker="AFLT")
