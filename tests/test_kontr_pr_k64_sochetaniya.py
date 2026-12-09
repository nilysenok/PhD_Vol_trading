"""K64: `razryv_otkr.ili` у S2 с `sila` = `polosa` (K28) и `polosa_razryva` (K30) — определения оценки те же, что у основного `sila` S2; сторона по знаку разрыва (K46), пороги сторон — `porog_storon`
блока к обоим условиям (K48). У S1 `ili` с этими `sila` по-прежнему ошибка загрузки. `vyhod_vremya` вместе с `ili`, `porog_storon`, `zapret_korotkih`, `zapas_do_celi` и без снятия запретов — выход по закрытию бара.
Синтетика с известным ответом (независимые формулы — циклы и `statistics`), мутанты — подмена текста модулей. Сети и настоящих данных нет."""
import dataclasses
import statistics

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k30 as P
import kontr_pr_k42 as T42
from moex_volatility.kontr.pravila import ili as il, razryv_otkr, storony, variant, vnutridnevnye as vn

PS = {"dlinnye": 2.0, "korotkie": 3.0}


def var(ili, osn=("polosa_doh", 5, 2.0), cel=0.5, **kw):
    """Вариант: у S2 основное условие osn, `ili` и поля блока kw; S1 — простой `z`."""
    b = {**K.ro(osn[0], osn[1], osn[2], cel), "ili": ili, **kw}
    return variant.iz_slovarya({"id": "k64_t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", K.ro("z", 5, 1.5)), "S2": K.pravila_d("razryv_otkr", b)})


def s2(ili, *a, **kw):
    return var(ili, *a, **kw).S2


def ili_(sila, okno=5, porog=2.0):
    return {"sila": sila, "okno": okno, "porog": porog}


def signal_dnya(dni, p, modul=razryv_otkr, f=None):
    """(длинная, короткая) последнего дня; f(vh, d, r) — свой вызов (мутанты)."""
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    dl, kr = f(vh, d, p.razryv_otkr) if f else modul.signal(vh, d, p.razryv_otkr)
    return bool(dl[-1]), bool(kr[-1])


def dni_razryvov(gD, c=100.0):
    """История `ISTORIYA_G` (M = 0,01, S = 0,01 по окну 5) и день D с разрывом gD, закрытием c (плоские закрытия 100 — основное `polosa_doh` молчит)."""
    return P.dni_po_razryvam(list(P.ISTORIYA_G) + [gD], [100.0] * 6 + [c])[0]


# --- загрузка ---
@pytest.mark.parametrize("sila", ["polosa", "polosa_razryva"])
def test_zagruzchik_s2_prinimaet_ili(sila):
    assert s2(ili_(sila)).razryv_otkr.ili.sila == sila
    assert s2(ili_(sila), porog_storon=PS, zapret_korotkih=True, zapas_do_celi=0.3, vyhod_vremya="15:00")      # сочетание AR01 + `ili` + `vyhod_vremya`


@pytest.mark.parametrize("sila", ["polosa", "polosa_razryva"])
def test_zagruzchik_s1_ne_prinimaet_ili_polosa(sila):
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", {**K.ro("z", 5, 1.5, 0.5), "ili": ili_(sila)}), "S2": K.pravila_d("razryv_otkr", K.ro("polosa_doh", 5, 2.0, 0.5))})


@pytest.mark.parametrize("sila", ["polosa_10m", "vchera_polosa", "diapazon", "atr"])
def test_prochie_sily_ili_po_prezhnemu_oshibka(sila):
    with pytest.raises(variant.VariantOshibka):
        s2(ili_(sila))


def test_hesh_otlichaet_sily_ili():
    assert len({variant.hesh(var(ili_(x))) for x in ("polosa_doh", "polosa", "polosa_razryva")}) == 3


# --- сигнал: `polosa` ---
def sig_polosa(o, ili=None, osn=("polosa_doh", 5, 2.0)):
    p = s2(ili_("polosa") if ili is None else ili, osn)
    return signal_dnya(T42.dni_doh(o), p)


def etalon_polosa(o, okno=5, porog=2.0):
    """Независимо: SMA и σ (ddof = 1) по okno закрытиям C(D−okno) … C(D−1); длинная при O ≤ SMA − k·σ, короткая при O ≥ SMA + k·σ."""
    w = list(T42.ZAKR[-okno:])
    m, sd = statistics.mean(w), statistics.stdev(w)
    return o <= m - porog * sd, o >= m + porog * sd


@pytest.mark.parametrize("o", [90.0, 95.0, 100.0, 115.0, 118.0])
def test_ili_polosa_izvestnyj_otvet(o):
    """Основное `polosa_doh` (m = 0,02, σ ≈ 0,1095 → границы ≈ ∓0,2) молчит; решает только `ili` = `polosa`: SMA ≈ 104,74, σ ≈ 5,76 → ≤ 93,2 длинная, ≥ 116,3 короткая."""
    assert sig_polosa(o, osn=("polosa_doh", 5, 2.0)) == etalon_polosa(o)
    assert signal_dnya(T42.dni_doh(o), s2(ili_("polosa_doh", 5, 50.0))) == (False, False)      # без второго условия — сигнала нет (порог недостижим)
    assert (etalon_polosa(o)[0] or etalon_polosa(o)[1]) == (o in (90.0, 118.0))


def test_ili_polosa_storona_po_znaku_razryva():
    """Длинная при O = 90 (разрыв вниз), короткая при O = 118 (разрыв вверх): знак разрыва g = O / C(D−1) − 1, а не сторона полосы."""
    assert sig_polosa(90.0) == (True, False) and sig_polosa(118.0) == (False, True)


# --- сигнал: `polosa_razryva` ---
@pytest.mark.parametrize("gD,ozhid", [(-0.05, (True, False)), (-0.01, (True, False)), (-0.009, (False, False)), (0.0, (False, False)), (0.029, (False, False)), (0.03, (False, True)), (0.05, (False, True))])
def test_ili_polosa_razryva_izvestnyj_otvet(gD, ozhid):
    """M = 0,01, S = 0,01 (руками, окно 5): длинная при G ≤ −0,01, короткая при G ≥ 0,03 (граница включена); основное `polosa_doh` на плоских закрытиях молчит."""
    gg = [np.nan] + list(P.ISTORIYA_G[1:]) + [gD]
    ruchn = P.signal_ruchnoj(gg, 6, 5, 2.0)
    assert (ruchn == 1, ruchn == -1) == ozhid
    assert signal_dnya(dni_razryvov(gD), s2(ili_("polosa_razryva"))) == ozhid
    assert signal_dnya(dni_razryvov(gD), s2(ili_("polosa_doh", 5, 50.0))) == (False, False)


@pytest.mark.parametrize("gD,korotkie,ozhid", [(0.035, 3.0, (False, False)), (0.035, 2.0, (False, True)), (-0.015, 3.0, (True, False))])
def test_porog_storon_primenyaetsya_k_ili(gD, korotkie, ozhid):
    """`porog_storon` блока заменяет `porog` и у `ili`: короткая при G ≥ 0,01 + k·0,01 (k = 3 — 0,04; k = 2 — 0,03), длинная при k = 2 — G ≤ −0,01."""
    p = s2(ili_("polosa_razryva"), porog_storon={"dlinnye": 2.0, "korotkie": korotkie})
    assert signal_dnya(dni_razryvov(gD), p) == ozhid


# --- сделки ---
def den_vyhoda(o, c5, c):
    """Бары 0…4 плоские по o, бар 5 (10:40) закрывается в c5, бары 6…11 плоские по c."""
    return K.pl(o, 5) + [(o, c5, o, c5)] + K.pl(c, 6)


def sdelki(vyhod_vremya, e, gD=-0.05):
    dni, zakr, o = P.dni_po_razryvam(list(P.ISTORIYA_G) + [gD, 0.0], [100.0] * 6 + [99.0, 99.0])
    dni[6] = den_vyhoda(o[6], 97.0, 99.0)
    p = s2(ili_("polosa_razryva"), porog_storon=PS, zapret_korotkih=True, zapas_do_celi=0.3, vyhod_vremya=vyhod_vremya)
    x = K.baru(K.istochnik(dni), p, razryv_otkr)
    return o[6], x[3][e]["AFLT"][0]


@pytest.mark.parametrize("e", [0, 1])
def test_sdelka_ili_s_vyhodom_po_vremeni(e):
    """Сделка `ili` (`polosa_razryva`, G = −0,05) с `porog_storon`, `zapret_korotkih`, `zapas_do_celi` 0,3 % выходит по закрытию бара 10:40 (97) при `vyhod_vremya` и по открытию бара 6 (99 ≥ U) без него."""
    o, tr = sdelki("10:40", e)
    assert tr.tolist() == [[72.0 + e, 1.0, pytest.approx(np.log(97.0 / o)), 2 * K.COMM]]
    o, tr = sdelki(None, e)
    assert tr.tolist() == [[72.0 + e, 1.0, pytest.approx(np.log(99.0 / o)), 2 * K.COMM]]


# --- мутанты ---
def test_mutant_sila_ili_beretsya_ot_osnovnogo_padaet():
    mut = K.mut(il, "sila=r.ili.sila,", "sila=r.sila,")
    p = s2(ili_("polosa_razryva"))
    r = dataclasses.replace(p.razryv_otkr, porog_storon=None)
    f = lambda vh, d, rr: mut.signal(razryv_otkr.signal, vh, d, rr, None)
    assert signal_dnya(dni_razryvov(-0.05), dataclasses.replace(p, razryv_otkr=r)) == (True, False)
    assert signal_dnya(dni_razryvov(-0.05), dataclasses.replace(p, razryv_otkr=r), f=f) == (False, False)


def test_mutant_porog_storon_ne_k_ili_padaet():
    mut = K.mut(storony, "i = None if r.ili is None else replace(r.ili, porog=porog)", "i = r.ili")
    p = s2(ili_("polosa_razryva"), porog_storon={"dlinnye": 2.0, "korotkie": 3.0})
    f = lambda vh, d, rr: mut.signal(razryv_otkr.signal, vh, d, rr, None)
    assert signal_dnya(dni_razryvov(0.035), p) == (False, False)
    assert signal_dnya(dni_razryvov(0.035), p, f=f) == (False, True)


def test_mutant_ili_polosa_u_s1_padaet():
    mut = K.mut(il, 'd.startswith("S2.")', "True")
    r = dataclasses.replace(s2(ili_("polosa")).razryv_otkr, sila="z")

    def v(usl, msg):
        if not usl:
            raise variant.VariantOshibka(msg)
    with pytest.raises(variant.VariantOshibka):
        il.proverit(r, "S1.razryv_otkr", v)
    mut.proverit(r, "S1.razryv_otkr", v)                                 # мутант (проверка «только у S2» убрана) S1 пропускает — ошибки нет
    il.proverit(dataclasses.replace(r, sila="polosa_doh"), "S2.razryv_otkr", v)      # у S2 при основном polosa_doh — без ошибки


def test_mutant_polosa_vmesto_polosy_razryva_padaet():
    mut = K.mut(razryv_otkr, 'if r.sila == "polosa_razryva":                                   # K30: полоса по ряду самих разрывов',
                'if r.sila == "polosa_razryva" and False:')
    p = s2(ili_("polosa_razryva"))
    assert signal_dnya(dni_razryvov(-0.05), p) == (True, False)
    assert signal_dnya(dni_razryvov(-0.05), p, modul=mut) != (True, False)
