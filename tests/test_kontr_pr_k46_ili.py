"""K46: `razryv_otkr.ili` на синтетике с известным ответом — объединение двух условий «или», сторона по знаку разрыва, объединение до `maks_signalov`, свои `okno` и `porog` у второго условия.
История — `ZAKR` K42 (доходности +10 %, −10 %, …), день D = 6 плоский с открытием O."""
import math
import statistics

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T42
from moex_volatility.kontr.pravila import razryv_otkr, signaly, vnutridnevnye as vn

ZAKR = T42.ZAKR
ZAKR_VVERH = (100.0, 110.0, 121.0, 133.1, 146.41, 163.9792)        # доходности +10 % ×4 и +12 %: m ≈ 0,104, σ ≈ 0,0089


def etalon_z(zakr, okno, o):
    """Независимо: z = ln(O / C(D−1)) / σ, σ (ddof = 1) — ln(C(d) / C(d−1)) по okno дням d ≤ D−1."""
    k = len(zakr)
    sd = statistics.stdev([math.log(zakr[d] / zakr[d - 1]) for d in range(k - okno, k)])
    return math.log(o / zakr[-1]) / sd


def sig(o, osn, ili=None, zakr=ZAKR):
    """(длинная, короткая) дня D = len(zakr): osn = (sila, okno, porog), ili = (sila, okno, porog) | None."""
    kw = {} if ili is None else {"ili": {"sila": ili[0], "okno": ili[1], "porog": ili[2]}}
    p = T42.s2(T42.blok(osn[0], osn[1], osn[2], **kw))
    dl, kr = T42.signal(T42.dni_doh(o, zakr), p.razryv_otkr)
    return bool(dl[-1]), bool(kr[-1])


def test_nezavisimaya_formula_podtverzhdaet_ishodnye_chisla():
    assert etalon_z(ZAKR, 5, 90.0) == pytest.approx(-1.64, abs=0.03) and abs(etalon_z(ZAKR, 5, 96.0)) < 1.5 and etalon_z(ZAKR, 5, 85.0) < -2.0
    assert T42.ruchnoj(ZAKR, 5, 6)[1] == pytest.approx(0.1095, abs=1e-3)


def test_tolko_pervoe_uslovie_tolko_vtoroe_oba_ni_odno():
    z15, pd25, pd10 = ("z", 5, 1.5), ("polosa_doh", 5, 2.5), ("polosa_doh", 5, 1.0)
    assert sig(90.0, z15) == (True, False) and sig(90.0, pd25) == (False, False) and sig(90.0, z15, pd25) == (True, False)      # только основное
    z30 = ("z", 5, 3.0)
    assert sig(95.0, z30) == (False, False) and sig(95.0, pd10) == (True, False) and sig(95.0, z30, pd10) == (True, False)      # только `ili`
    assert sig(85.0, z15, pd10) == (True, False)                                                                              # оба
    assert sig(104.0, z15, pd25) == (False, False)                                                                            # ни одно


def test_vtoroe_uslovie_so_svoimi_okno_i_porog():
    """Основное z с окном 10 (истории 6 дней нет — условия нет); `ili` — polosa_doh окно 5 порог 1,0 даёт сигнал: окно и порог берутся из `ili`, а не из основного."""
    assert sig(95.0, ("z", 10, 1.5)) == (False, False)
    assert sig(95.0, ("z", 10, 1.5), ("polosa_doh", 5, 1.0)) == (True, False)
    assert sig(95.0, ("z", 10, 1.5), ("polosa_doh", 5, 9.0)) == (False, False)


def test_storona_po_znaku_razryva_a_ne_po_usloviyu():
    """Ряд +10 % ×4, +12 %: у `polosa_doh` порог 0,5 при разрыве +4,9 % условие «длинная» (g < m − 0,5σ); без `ili` — длинная, с `ili` сторона по знаку разрыва — короткая."""
    o = 172.0
    assert sig(o, ("polosa_doh", 5, 0.5), zakr=ZAKR_VVERH) == (True, False)
    assert sig(o, ("polosa_doh", 5, 0.5), ("polosa_doh", 5, 0.5), zakr=ZAKR_VVERH) == (False, True)


def test_nulevoj_razryv_sdelki_net():
    zakr = ZAKR[:-1] + (100.0,)
    dl, kr = T42.signal(T42.dni_doh(100.0, zakr), T42.s2(T42.blok("z", 5, 0.1, ili={"sila": "polosa_doh", "okno": 5, "porog": 0.1})).razryv_otkr)
    assert not dl[-1] and not kr[-1]


def sdelki(ist, p, chislo, tiker):
    vh = ist.ryad("10m", "osnovnaya", tiker, False, "osnovnaya")
    return razryv_otkr.sdelki(vh, vn.Dni(vh), (np.ones(vh.n, dtype=bool),) * 2, p, 0, 0, None, chislo)


def test_ob_edinenie_do_maks_signalov():
    """Основное z 1,5, `ili` polosa_doh 1,0: бумага A (O = 90) — по обоим, бумага B (O = 96) — только по `ili` (z ≈ −1,05). Число сигналов дня = 2 (без `ili` было бы 1):
    при `maks_signalov` 1 сделок нет ни по одной бумаге; при 2 — по обеим."""
    a, b = K.df_iz(T42.dni_doh(90.0)), K.df_iz(T42.dni_doh(96.0))
    ist = signaly.Istochnik(lambda tf: {"AFLT": a, "ALRS": b}, lambda tf: K.indeks_df(7), None)
    ili = {"ili": {"sila": "polosa_doh", "okno": 5, "porog": 1.0}}
    p1, p2 = (T42.s2(T42.blok("z", 5, 1.5, maks_signalov=m, **ili)) for m in (1, 2))
    ch = razryv_otkr.chislo_signalov(ist, p1, False, "osnovnaya", None)
    assert list(ch.values()) == [2]
    assert sdelki(ist, p1, ch, "AFLT") == [] and sdelki(ist, p1, ch, "ALRS") == []
    assert len(sdelki(ist, p2, ch, "AFLT")) == 1 and len(sdelki(ist, p2, ch, "ALRS")) == 1
    p0 = T42.s2(T42.blok("z", 5, 1.5, maks_signalov=1))
    assert list(razryv_otkr.chislo_signalov(ist, p0, False, "osnovnaya", None).values()) == [1]       # без `ili` — одна бумага (A)
