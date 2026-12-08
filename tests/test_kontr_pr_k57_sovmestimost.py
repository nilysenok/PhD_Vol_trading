"""K57: новые поля работают вместе с `ves.posle`, `ves.mnozhitel`, `zapas_do_celi`, `maks_signalov` и между собой там, где допустимо: исход дня у `posle` считается по состоявшимся сделкам дня (после новых отборов),
множитель `po_sigme` входит в исход дня; отбор — вес не меняет."""
import pytest

import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k57 as H
import test_kontr_pr_k57_po_sigme as TS

L, W = "L", "W"
POSLE = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}


def ves(**kw):
    return {"mnozhitel": 1.0, "posle": POSLE, **kw}


@pytest.mark.parametrize("e", [0, 1])
def test_otbor_po_itogu_vmeste_s_posle(e):
    """Дни [0, 1, 3, 4] (см. `_otbor`); исходы по состоявшимся сделкам: день 0 убыток → вес дня 1 = 0,5; день 1 убыток → день 3 — 0,5 (дни без сделок пропущены); день 3 прибыль → день 4 — 1."""
    x = H56.baru(H56.seriya({"AFLT": [L, L, W, W, L]}), H56.p_ves(ves(), maks_signalov=5, otbor_po_itogu={"min_sdelok": 2}))
    assert H56.dni_sdelok(x, e, "AFLT") == [0, 1, 3, 4] and H56.vesa(x, e, "AFLT") == [1.0, 0.5, 0.5, 1.0]


@pytest.mark.parametrize("e", [0, 1])
def test_pauza_vmeste_s_posle(e):
    x = H56.baru(H56.seriya({"AFLT": [L] * 7}), H56.p_ves(ves(), maks_signalov=5, pauza_bumagi=2))
    assert H56.dni_sdelok(x, e, "AFLT") == [0, 3, 6] and H56.vesa(x, e, "AFLT") == [1.0, 0.5, 0.5]


@pytest.mark.parametrize("e", [0, 1])
def test_pauza_i_otbor_s_mnozhitelem_ves_poverh(e):
    """`ves.mnozhitel` > 1 умножает позицию в общем счёте поверх отбора (число сделок то же); отбор вес не меняет: веса сделок по комиссии строки — 1 (без `mnozhitel`)."""
    for pole in ({"pauza_bumagi": 2}, {"otbor_po_itogu": {"min_sdelok": 2}}):
        x = H56.baru(H56.seriya({"AFLT": [L] * 5}), H56.p_ves({"mnozhitel": 2.5}, maks_signalov=5, **pole))
        assert H56.vesa(x, e, "AFLT") == [1.0] * len(H56.dni_sdelok(x, e, "AFLT")) and len(H56.dni_sdelok(x, e, "AFLT")) in (2, 2)


@pytest.mark.parametrize("e", [0, 1])
def test_po_sigme_vmeste_s_otborom_i_pauzoj_otbor_ne_zavisit_ot_vesa(e):
    plan = {"AFLT": [L, L, W, W, L]}
    for pole, ozh in (({"otbor_po_itogu": {"min_sdelok": 2}}, [0, 1, 3, 4]), ({"pauza_bumagi": 1}, [0, 2, 4])):
        x = H56.baru(H.seriya(plan, TS.AMP), H.p_ves({"mnozhitel": 1.0, "po_sigme": {"okno": 20, "znak": "obratno", "predel": 3.0}}, **pole))
        assert H56.dni_sdelok(x, e, "AFLT") == ozh


@pytest.mark.parametrize("e", [0, 1])
def test_vse_tri_polya_vmeste_s_posle_i_zapasom_zagruzhayutsya_i_schitayutsya(e):
    """`po_sigme` + `posle` + `otbor_po_itogu` + `zapas_do_celi` + `maks_signalov` + `ves.mnozhitel` — загрузка и счёт без ошибок; сделки те же, что без `po_sigme`."""
    o3, o16 = T49.otkr(3.0), T49.otkr(1.6)
    porog = ((101.0 - o3) / 2 / o3 * 100.0 + (101.0 - o16) / 2 / o16 * 100.0) / 2
    v = {"mnozhitel": 1.5, "po_sigme": {"okno": 20, "znak": "pryamo", "predel": 1.3}, "posle": POSLE}
    plan = {"AFLT": [L, (L, 1.6), L, W, L]}
    x = H56.baru(H.seriya(plan), H.p_ves(v, otbor_po_itogu={"min_sdelok": 3}, zapas_do_celi=porog))      # история 100 / 101 у всех бумаг: пороги `T49.otkr` верны
    y = H56.baru(H.seriya(plan), T.pravila(otbor_po_itogu={"min_sdelok": 3}, zapas_do_celi=porog, maks_signalov=5))
    assert H56.dni_sdelok(x, e, "AFLT") == H56.dni_sdelok(y, e, "AFLT") == [0, 2, 3, 4]
