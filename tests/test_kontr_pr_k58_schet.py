"""K58: общий счёт (`pokazateli_schet.barnye_ryady`) — те же сделки и ряды, что при прямом вызове блока (`razryv_otkr.baru`): число сделок, позиция, доход, комиссия, столбцы сделок;
`ves.mnozhitel` умножает поверх; `porog_sigma`, `cel_sigma`, `kvantil` вес не меняют."""
import pytest

import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k58 as H
import test_kontr_pr_k56_schet as S

B = H.BUMAGI
PSIG = {"klass": "nizkaya", "dlinnye": 1.8, "korotkie": 1.8}


@pytest.mark.parametrize("m", [1.0, 1.8])
def test_porog_sigma_obshchij_schet_raven_pryamomu_vyzovu(m):
    dni = H.seriya({t: [("L", 2.0), ("L", 2.0), ("W", 3.0)] for t in B})
    kw = dict(porog_storon=H.PS, porog_sigma=PSIG, maks_signalov=9)
    prjamoj = H56.baru(dni, H.pravila(**kw))
    a = S.obshchij(dni, H.pravila(ves={"mnozhitel": m}, **kw)) if m > 1 else S.obshchij(dni, H.pravila(**kw))
    n = sum(len(H56.stroki(prjamoj, 0, t)) for t in B)
    assert S.chislo(a, 0) == S.chislo(prjamoj, 0) == n and S.chislo(a, 1) == S.chislo(prjamoj, 1) == sum(len(H56.stroki(prjamoj, 1, t)) for t in B) and n >= 9
    S.rovno(a, prjamoj, m)
    assert S.chislo(S.obshchij(dni, H.pravila(porog_storon=H.PS, maks_signalov=9)), 0) == 0                    # контроль: без `porog_sigma` сделок нет (|z| = 2 < 2,5)


@pytest.mark.parametrize("m", [1.0, 2.0])
def test_cel_sigma_obshchij_schet_raven_pryamomu_vyzovu_s_mnozhitelem(m):
    plan = {B[0]: ["W", "L"], B[9]: ["W", "L"], B[12]: ["L", "W"], B[16]: ["W", "W"]}
    dni = H.seriya(plan)
    kw = dict(cel_sigma={"klass": "vysokaya", "cel": 0.25}, maks_signalov=5)
    prjamoj = H56.baru(dni, H.pravila(**kw))
    base = H56.baru(dni, H.pravila(maks_signalov=5))
    a = S.obshchij(dni, H.pravila(ves={"mnozhitel": m}, **kw)) if m > 1 else S.obshchij(dni, H.pravila(**kw))
    assert S.chislo(a, 0) == S.chislo(prjamoj, 0) == S.chislo(base, 0) == 8 and S.chislo(a, 1) == S.chislo(prjamoj, 1) == 8
    S.rovno(a, prjamoj, m)
    assert any((H56.stroki(prjamoj, 0, t)[:, 2] != H56.stroki(base, 0, t)[:, 2]).any() for t in (B[9], B[12], B[16]))      # контроль: цель класса меняет доход, не число сделок


def test_kvantil_obshchij_schet_raven_pryamomu_vyzovu():
    dni = {t: H.dni_cen(H.CENY + [101.5, 101.5]) for t in B}
    p = T.T49.pravila(**{**H.BAZA_K, "okno": 5, "porog_storon": {"dlinnye": 50.0, "korotkie": 50.0}, "ili": {"sila": "kvantil", "okno": 5, "porog_storon": {"dlinnye": 0.99, "korotkie": 0.6}}})
    prjamoj, a = H56.baru(dni, p), S.obshchij(dni, p)
    assert S.chislo(a, 0) == S.chislo(prjamoj, 0) == 17 and S.chislo(a, 1) == S.chislo(prjamoj, 1) == 17
    S.rovno(a, prjamoj)
