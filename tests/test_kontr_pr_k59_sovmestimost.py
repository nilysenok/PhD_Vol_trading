"""K59: новые поля работают вместе с базой AR01 (`ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov`) и между собой: отбор считается после `maks_signalov` и `zapas_do_celi`,
до паузы бумаги; вес (`posle`, `tormoz`) считается по состоявшимся сделкам дня после отборов, отбор вес не меняет."""
import pytest

import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k59 as H

POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
VES = {"mnozhitel": 1.5, "posle": POSLE, "tormoz": {"prosadka": 2.0, "koef": 0.5}}
AR01 = dict(porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, zapas_do_celi=0.3, ili={"sila": "polosa_doh", "okno": 20, "porog": 2.0}, maks_signalov=5)
OD = {"gruppy": "otrasli", "porog": 1.0, "rezhim": "odin"}
VO = {"okno": 20, "maks": 1e9}                                                       # не отбирает ничего: вчерашний объём в любом случае не больше миллиарда медиан


def storony(z, **kw):
    p = T.pravila(pr_kw={"ves": VES}, **{**AR01, **kw})
    return {t: s for t, s in T.sd17(T.dni17(z), p).items()}, T.sd17(T.dni17(z), p, e=1)


@pytest.mark.parametrize("pole", [{}, {"otrasl_odin": OD}, {"vchera_obem": VO}, {"otrasl_odin": OD, "vchera_obem": VO}], ids=["bez", "otrasl", "obem", "oba"])
def test_baza_ar01_s_novymi_polyami_schitaetsya_i_otbor_bez_effekta_ne_menyaet_sdelki(pole):
    z = {"LKOH": -3.0, "SBER": -3.0}                                                  # разные группы: соседей с повтором нет
    assert storony(z, **pole) == ({"LKOH": 1.0, "SBER": 1.0},) * 2


def test_otrasl_odin_v_baze_ar01_otbiraet_povtory():
    z = {"LKOH": -3.0, "NVTK": -3.0, "SBER": -3.0}
    assert storony(z, otrasl_odin=OD) == ({"SBER": 1.0},) * 2
    assert storony(z, otrasl_odin={**OD, "rezhim": "vmeste"}) == ({"LKOH": 1.0, "NVTK": 1.0},) * 2


def test_otbor_posle_maks_signalov():
    """`maks_signalov` считает все сигналы дня (3 > 2) до отбора по отрасли: сделок нет и при `vmeste`, где отбор оставил бы две."""
    z = {"LKOH": -3.0, "NVTK": -3.0, "SBER": -3.0}
    assert storony(z, maks_signalov=2, otrasl_odin={**OD, "rezhim": "vmeste"}) == ({},) * 2
    assert storony(z, maks_signalov=3, otrasl_odin={**OD, "rezhim": "vmeste"}) == ({"LKOH": 1.0, "NVTK": 1.0},) * 2


@pytest.mark.parametrize("e", [0, 1])
def test_otrasl_posle_zapasa_i_do_pauzy_bumagi(e):
    """LKOH сигналит 4 дня подряд, NVTK — только в день 0 (там повтор: LKOH отсеян, паузы нет). Пауза 1 день: LKOH — дни 1 и 3 (день 2 — пауза после дня 1). Если бы отсев шёл после паузы, день 0 включил бы паузу и LKOH торговал бы в дни 2."""
    plan = {"LKOH": ["L"] * 4, "NVTK": ["L", None, None, None]}
    x = H56.baru(H56.seriya(plan), T.pravila(maks_signalov=5, otrasl_odin=OD, pauza_bumagi=1))
    assert H56.dni_sdelok(x, e, "LKOH") == [1, 3] and H56.dni_sdelok(x, e, "NVTK") == []
    y = H56.baru(H56.seriya(plan), T.pravila(maks_signalov=5, pauza_bumagi=1))
    assert H56.dni_sdelok(y, e, "LKOH") == [0, 2] and H56.dni_sdelok(y, e, "NVTK") == [0]      # контроль: без отбора


@pytest.mark.parametrize("e", [0, 1])
def test_vesa_posle_i_tormoz_po_sostoyavshimsya_sdelkam_posle_otbora(e):
    """Исход дня для `posle` и ряд тормоза идут по сделкам, оставшимся после отбора по отрасли: день 0 (LKOH и NVTK отсеяны) сделок не даёт — вес дня 1 не меняется; без отбора день 0 — убыток, вес дня 1 — 0,5."""
    plan = {"LKOH": ["L", "L", "L"], "NVTK": ["L", None, None]}
    ves = {"mnozhitel": 1.0, "posle": {"ishod": "ubytok", "dnej": 1, "koef": 0.5}}
    s_otborom = H56.baru(H56.seriya(plan), T.pravila(pr_kw={"ves": ves}, maks_signalov=5, otrasl_odin=OD))
    bez = H56.baru(H56.seriya(plan), T.pravila(pr_kw={"ves": ves}, maks_signalov=5))
    assert H56.dni_sdelok(s_otborom, e, "LKOH") == [1, 2] and H.vesa(s_otborom, e, "LKOH", 0.0005) == [1.0, 0.5]
    assert H56.dni_sdelok(bez, e, "LKOH") == [0, 1, 2] and H.vesa(bez, e, "LKOH", 0.0005) == [1.0, 0.5, 0.5]
