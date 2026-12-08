"""K59, `razryv_otkr.otrasl_odin`: сосед — другая бумага той же группы с z на тот же день; повтор — тот же знак и |z| ≥ porog; `odin` — сделка без повтора (бумага без соседей проходит), `vmeste` — только с повтором;
z — тем же расчётом, что `sila = z`; сама бумага соседом не считается; чужая группа и сосед без z не считаются. 17 бумаг, история `HIST20`, день D = 24 (`kontr_pr_k51.dni17`)."""
import numpy as np
import pytest

import kontr_pr_k51 as T
import kontr_pr_k59 as H
from moex_volatility.kontr.pravila import otrasl_odin as oo, razryv_otkr, vnutridnevnye as vn

OD = {"gruppy": "otrasli", "porog": 1.0, "rezhim": "odin"}


def storony(z, e=0, bez_d=(), ploskie=(), **od):
    """{тикер: сторона сделки} S1 с `otrasl_odin` (поля od — замены записи): сигнал при |z| ≥ 1,5 (порог блока)."""
    p = T.pravila(otrasl_odin={**OD, **od})
    return T.sd17(T.dni17(z, bez_d=bez_d, ploskie=ploskie), p, e=e)


def bez_polya(z, e=0):
    return T.sd17(T.dni17(z), T.pravila(), e=e)


@pytest.mark.parametrize("e", [0, 1])
def test_dva_soseda_v_odnu_storonu_odin_blokiruet_vmeste_propuskaet(e):
    z = {"LKOH": -3.0, "NVTK": -2.0}
    assert bez_polya(z, e) == {"LKOH": 1.0, "NVTK": 1.0}                                  # контроль: без поля обе бумаги торгуют
    assert storony(z, e) == {}
    assert storony(z, e, rezhim="vmeste") == {"LKOH": 1.0, "NVTK": 1.0}


@pytest.mark.parametrize("e", [0, 1])
def test_bumaga_bez_povtora_sosedej_prohodit_u_odin_i_ne_prohodit_u_vmeste(e):
    z = {"LKOH": -3.0}
    assert storony(z, e) == {"LKOH": 1.0}                                                 # сама бумага соседом не считается
    assert storony(z, e, rezhim="vmeste") == {}


@pytest.mark.parametrize("e", [0, 1])
def test_znak_ravno_storone_sdelki_protivopolozhnyj_znak_ne_povtor(e):
    z = {"LKOH": -3.0, "NVTK": 2.0}
    assert bez_polya(z, e) == {"LKOH": 1.0, "NVTK": -1.0}
    assert storony(z, e) == {"LKOH": 1.0, "NVTK": -1.0}                                  # у соседа знак другой — повтора нет, обе проходят
    assert storony(z, e, rezhim="vmeste") == {}
    z2 = {"LKOH": 3.0, "NVTK": 2.0}                                                       # оба вверх — повтор у коротких
    assert storony(z2, e) == {} and storony(z2, e, rezhim="vmeste") == {"LKOH": -1.0, "NVTK": -1.0}


@pytest.mark.parametrize("e", [0, 1])
def test_porog_soseda_po_modulyu_z(e):
    z = {"LKOH": -3.0, "NVTK": -1.2}                                                      # у NVTK z ниже порога блока 1,5: сам не торгует, но как сосед даёт повтор при porog ≤ 1,2
    assert storony(z, e, porog=1.0) == {}
    assert storony(z, e, porog=1.0, rezhim="vmeste") == {"LKOH": 1.0}
    assert storony(z, e, porog=1.5) == {"LKOH": 1.0}
    assert storony(z, e, porog=1.5, rezhim="vmeste") == {}


@pytest.mark.parametrize("e", [0, 1])
def test_chuzhaya_gruppa_ne_sosed(e):
    assert storony({"LKOH": -3.0, "SBER": -3.0}, e) == {"LKOH": 1.0, "SBER": 1.0}
    assert storony({"LKOH": -3.0, "SBER": -3.0}, e, rezhim="vmeste") == {}
    assert storony({"LKOH": -3.0, "SBER": -3.0, "MOEX": -2.0}, e) == {"LKOH": 1.0}       # SBER и MOEX — одна группа: повтор друг у друга


@pytest.mark.parametrize("e", [0, 1])
def test_sosed_bez_z_ne_sosed(e):
    """Сосед без бара дня D или с плоской историей (σ не определена) не считается соседом: бумага остаётся без соседей."""
    z = {"LKOH": -3.0, "NVTK": -3.0}
    assert storony(z, e, bez_d=("NVTK",)) == {"LKOH": 1.0}
    assert storony(z, e, bez_d=("NVTK",), rezhim="vmeste") == {}
    assert storony(z, e, ploskie=("NVTK",)) == {"LKOH": 1.0}


@pytest.mark.parametrize("e", [0, 1])
def test_gruppy_iz_drugogo_fajla(e):
    """`pary`: AFLT в файле нет — соседей нет; LKOH и TATN — пара."""
    assert storony({"AFLT": -3.0, "VTBR": -3.0}, e, gruppy="pary") == {"AFLT": 1.0, "VTBR": 1.0}
    assert storony({"LKOH": -3.0, "TATN": -3.0, "NVTK": -3.0}, e, gruppy="pary") == {"NVTK": 1.0}
    assert storony({"LKOH": -3.0, "NVTK": -3.0, "TATN": 0.0}, e, gruppy="otrasli") == {}
    assert storony({"LKOH": -3.0, "NVTK": -3.0}, e, gruppy="vse") == {}                   # `vse`: все бумаги — соседи
    assert storony({"LKOH": -3.0, "SBER": -3.0}, e, gruppy="vse") == {}


def test_z_soseda_tot_zhe_raschet_chto_sila_z():
    """z дня D = ln(O / C(D−1)) / σ: −s при открытии `T.T49.otkr(s)`; решение `razryv_otkr.signal` с `sila = z` по тому же z (порог 3,5 — ещё нет сигнала, 2,5 — есть)."""
    ist = T.istochnik(T.dni17({"AFLT": -3.0}))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    z = oo.z_ryada(vh, d)
    assert z[24] == pytest.approx(-3.0, abs=1e-9) and np.isnan(z[:20]).all()
    for porog, ozh in ((2.5, True), (3.5, False)):
        r = T.pravila(porog=porog).razryv_otkr
        assert bool(razryv_otkr.signal(vh, d, r)[0][24]) is ozh and bool(z[24] < -porog) is ozh


def test_tablica_soseda_i_kesh_ne_zavisyat_ot_poryadka_bumag():
    ist = T.istochnik(T.dni17({"LKOH": -3.0, "NVTK": -2.0, "TATN": 1.0}))
    vhs = {t: ist.ryad("10m", "osnovnaya", t, False, "osnovnaya") for t in H.BUMAGI}
    tab = oo.tablica(ist, T.pravila(otrasl_odin=OD), False, "osnovnaya")
    mn, mx, n = oo.sosedi_z(vhs["LKOH"], "LKOH", "otrasli", tab)
    assert (n[24], round(mn[24], 6), round(mx[24], 6)) == (2, -2.0, 1.0)
    mn, mx, n = oo.sosedi_z(vhs["SBER"], "SBER", "otrasli", tab)
    assert (n[24], mn[24], mx[24]) == (2, 0.0, 0.0)                                       # соседи SBER (VTBR, MOEX) — без разрыва, z = 0
