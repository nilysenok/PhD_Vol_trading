"""K60: новые поля работают вместе с базой AR01 (`ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov`) и между собой: отбор считается после `maks_signalov`;
вес (`posle`) считается по состоявшимся сделкам дня после отбора, отбор вес не меняет."""
import pytest

import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k59 as H59
import kontr_pr_k60 as H
from moex_volatility.kontr.pravila import dopusk_k60

POSLE = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}
VES = {"mnozhitel": 1.5, "posle": POSLE, "tormoz": {"prosadka": 2.0, "koef": 0.5}}
AR01 = dict(porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, zapas_do_celi=0.3, ili={"sila": "polosa_doh", "okno": 20, "porog": 2.0}, maks_signalov=5)
TRI = ("AFLT", "LKOH", "SBER")


def tri(k, **kw):
    """Три бумаги с одним рядом (ρ = −1 при k < 0, +1 при k > 0) и разрывом вниз в день D."""
    dni = H.dni_gv(*H.seriya_gv(24, k=k, amp=3.0), **kw)[0]
    return {t: dni for t in TRI}


def torg(dni, e, **kw):
    return H.torg_D(dni, T.pravila(pr_kw={"ves": VES}, **{**AR01, **kw}), e)


@pytest.mark.parametrize("e", [0, 1])
def test_baza_ar01_bez_novyh_polej_i_s_polyami_bez_effekta(e):
    dni = tri(-0.7)
    baza = torg(dni, e)
    assert baza == {t: 1.0 for t in TRI}
    assert torg(dni, e, sklonnost={"okno": 20, "maks": 0.0}) == baza            # ρ = −1 ≤ 0
    assert torg(dni, e, bez_bumag=["MTLR"]) == baza                              # исключённой бумаги нет в составе
    assert torg(dni, e, filtr_korotkih={"vid": "trend", "okno": 5, "znak": "nizhe"}) == baza      # длинные не затрагиваются
    assert torg(dni, e, sklonnost={"okno": 20, "maks": 0.0}, bez_bumag=["MTLR"], filtr_korotkih={"vid": "trend", "okno": 5, "znak": "vyshe"}) == baza


@pytest.mark.parametrize("e", [0, 1])
def test_polya_otbirayut_v_baze_ar01(e):
    assert torg(tri(0.7), e, sklonnost={"okno": 20, "maks": 0.0}) == {}          # ρ = +1 > 0 у всех
    assert torg(tri(-0.7), e, bez_bumag=["AFLT", "SBER"]) == {"LKOH": 1.0}
    kr = tri(-0.7, storona=1)                                                    # короткие сигналы; C(D−1) = 103,74 выше средней 5 закрытий 103,54
    assert torg(kr, e) == {t: -1.0 for t in TRI} and torg(kr, e, filtr_korotkih={"vid": "trend", "okno": 5, "znak": "vyshe"}) == torg(kr, e)
    assert torg(kr, e, filtr_korotkih={"vid": "trend", "okno": 5, "znak": "nizhe"}) == {}
    assert torg(tri(-0.7), e, sklonnost={"okno": 20, "maks": 0.0}, bez_bumag=["AFLT"]) == {"LKOH": 1.0, "SBER": 1.0}      # поля вместе — пересечение отборов


@pytest.mark.parametrize("e", [0, 1])
def test_otbor_posle_maks_signalov(e):
    """`maks_signalov` 2 при трёх сигналах — сделок нет, хотя отбор оставил бы одну или две; при 3 — отбор работает."""
    for pole in ({"bez_bumag": ["AFLT"]}, {"sklonnost": {"okno": 20, "maks": 0.0}}):
        assert torg(tri(-0.7), e, maks_signalov=2, **pole) == {}
    assert torg(tri(-0.7), e, maks_signalov=3, bez_bumag=["AFLT"]) == {"LKOH": 1.0, "SBER": 1.0}


@pytest.mark.parametrize("e", [0, 1])
def test_vesa_posle_po_sostoyavshimsya_sdelkam_posle_otbora(e):
    """NVTK — убыток в день 0, LKOH торгует дни 1 и 2: без отбора вес дня 1 — 0,5 (убыток накануне); с исключением NVTK день 0 сделок не даёт — вес дня 1 — 1, дня 2 — 0,5 (убыток дня 1)."""
    plan = {"LKOH": [None, "L", "L"], "NVTK": ["L", None, None]}
    ves = {"mnozhitel": 1.0, "posle": POSLE}
    s_otborom = H56.baru(H56.seriya(plan), T.pravila(pr_kw={"ves": ves}, maks_signalov=5, bez_bumag=["NVTK"]))
    bez = H56.baru(H56.seriya(plan), T.pravila(pr_kw={"ves": ves}, maks_signalov=5))
    assert H56.dni_sdelok(s_otborom, e, "LKOH") == [1, 2] and H59.vesa(s_otborom, e, "LKOH", 0.0005) == [1.0, 0.5] and H56.dni_sdelok(s_otborom, e, "NVTK") == []
    assert H56.dni_sdelok(bez, e, "LKOH") == [1, 2] and H59.vesa(bez, e, "LKOH", 0.0005) == [0.5, 0.5]


@pytest.mark.parametrize("e", [0, 1])
def test_pole_ne_menyaet_vesa_ostavshihsya_sdelok(e):
    """Отбор без действия (ничего не исключено) — те же веса, что и без поля."""
    plan = {"LKOH": [None, "L", "L"], "NVTK": ["L", None, None]}
    ves = {"mnozhitel": 1.0, "posle": POSLE}
    a = H56.baru(H56.seriya(plan), T.pravila(pr_kw={"ves": ves}, maks_signalov=5, bez_bumag=["MTLR"]))
    b = H56.baru(H56.seriya(plan), T.pravila(pr_kw={"ves": ves}, maks_signalov=5))
    assert H59.vesa(a, e, "LKOH", 0.0005) == H59.vesa(b, e, "LKOH", 0.0005) and H56.dni_sdelok(a, e, "NVTK") == H56.dni_sdelok(b, e, "NVTK") == [0]


def test_dopusk_k60_bez_poley_vozvrashchaet_te_zhe_massivy():
    """Все три поля `null` — допуск не меняется (и не копируется)."""
    import numpy as np
    ok = np.ones(5, dtype=bool)
    a, b = dopusk_k60.primenit(None, None, "AFLT", T.pravila(), "osnovnaya", ok, ok)
    assert a is ok and b is ok
