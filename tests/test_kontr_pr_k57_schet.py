"""K57: общий счёт (`pokazateli_schet.barnye_ryady`) — те же сделки и ряды, что при прямом вызове блока (`razryv_otkr.baru`): число сделок, позиция, доход, комиссия, столбцы сделок;
`ves.mnozhitel` умножает поверх множителя `po_sigme` и веса `posle`; отбор `otbor_po_itogu` и пауза `pauza_bumagi` вес не меняют."""
import pytest

import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k57 as H
import test_kontr_pr_k56_schet as S
import test_kontr_pr_k57_po_sigme as TS

L, W = "L", "W"
POSLE = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}


@pytest.mark.parametrize("m", [1.0, 2.0])
def test_po_sigme_obshchij_schet_raven_pryamomu_vyzovu_s_mnozhitelem(m):
    dni = H.seriya({H.BUMAGI[0]: [L, L, W], H.BUMAGI[16]: [L, W, L]}, TS.AMP)
    po = {"okno": 20, "znak": "obratno", "predel": 1.5}      # 2 · 1,5 · 5 = 15 ≤ 17
    prjamoj = H56.baru(dni, H.p_ves({"mnozhitel": 1.0, "po_sigme": po}, maks_signalov=5))
    a = S.obshchij(dni, H.p_ves({"mnozhitel": m, "po_sigme": po}, maks_signalov=5))
    assert S.chislo(a, 0) == S.chislo(prjamoj, 0) == 6 and S.chislo(a, 1) == S.chislo(prjamoj, 1) == 6
    S.rovno(a, prjamoj, m)
    assert H56.vesa(prjamoj, 0, H.BUMAGI[0]) != [1.0] * 3                                              # контроль: множитель не равен 1


@pytest.mark.parametrize("m", [1.0, 2.0])
def test_po_sigme_s_posle_obshchij_schet_raven_pryamomu_vyzovu(m):
    dni = H.seriya({"AFLT": [L, L, W, L], "ALRS": [L, None, W, W]}, TS.AMP)
    ves = {"po_sigme": {"okno": 20, "znak": "pryamo", "predel": 1.3}, "posle": POSLE}
    prjamoj = H56.baru(dni, H.p_ves({"mnozhitel": 1.0, **ves}, maks_signalov=5))
    a = S.obshchij(dni, H.p_ves({"mnozhitel": m, **ves}, maks_signalov=5))
    assert S.chislo(a, 0) == S.chislo(prjamoj, 0) == 7 and S.chislo(a, 1) == S.chislo(prjamoj, 1) == 7
    S.rovno(a, prjamoj, m)


@pytest.mark.parametrize("pole,plan,n", [({"otbor_po_itogu": {"min_sdelok": 2}}, [L, L, W, W, L], 4), ({"pauza_bumagi": 2}, [L] * 7, 3)], ids=["otbor", "pauza"])
@pytest.mark.parametrize("m", [1.0, 2.5])
def test_otbor_i_pauza_obshchij_schet_raven_pryamomu_vyzovu_s_mnozhitelem(pole, plan, n, m):
    dni = H56.seriya({"AFLT": plan, "ALRS": [L] * len(plan)})
    kw = dict(maks_signalov=5, **pole)
    prjamoj = H56.baru(dni, T.pravila(**kw))
    a = S.obshchij(dni, H56.p_ves({"mnozhitel": m}, **kw)) if m > 1 else S.obshchij(dni, T.pravila(**kw))
    assert S.chislo(a, 0) == S.chislo(prjamoj, 0) and S.chislo(a, 1) == S.chislo(prjamoj, 1)
    assert sum(len(H56.stroki(prjamoj, 0, t)) for t in ("AFLT",)) == n
    S.rovno(a, prjamoj, m)
