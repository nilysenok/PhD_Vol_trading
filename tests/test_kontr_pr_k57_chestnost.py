"""K57, честность: решение и вес сделки дня D известны к моменту входа — порча баров дня D после решения (при «закрытии t» — с бара 1, при «следующем баре» — с бара 2) и всех будущих дней не меняет ни сделки (бар входа, сторона),
ни вес сделок дней ≤ D (`ves.po_sigme`: σ и медиана — по дням до D), ни отбор `otbor_po_itogu` и `pauza_bumagi`; контроль: порча прошлого дня меняет решение."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k50 as T50
import kontr_pr_k56 as H56
import kontr_pr_k57 as H
import test_kontr_pr_k57_po_sigme as TS

L, W = "L", "W"
SEEDS = [11, 12, 13, 14, 15]
B = H.BUMAGI


def porcha(dni, k, bar, seed):
    return {t: T50.isportit(dd, k, bar, seed + j) for j, (t, dd) in enumerate(dni.items())}


def snimok(x, e, do_dnya, tikery):
    """{тикер: [(бар входа, сторона, вес по комиссии строки сделки)]} по сделкам дней ≤ do_dnya."""
    return {t: [(int(r[0]), float(r[1]), round(float(r[3]) / (2 * K.COMM), 9)) for r in H56.stroki(x, e, t) if int(r[0]) // H.NB - H.D0 <= do_dnya] for t in tikery}


PLAN_PS = {B[0]: [L, W, L, L], B[8]: [L, L, W, L], B[16]: [W, L, L, L]}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("den", [0, 1, 3])
@pytest.mark.parametrize("znak", ["obratno", "pryamo"])
def test_chestnost_po_sigme_ves_ne_zavisit_ot_dnya_D_posle_resheniya_i_budushchego(znak, den, e, seed):
    dni = H.seriya(PLAN_PS, TS.AMP)
    p = TS.p_(znak, 3.0)
    tik = list(PLAN_PS)
    chisto = snimok(H56.baru(dni, p), e, den, tik)
    isporcheno = snimok(H56.baru(porcha(dni, H56.D0 + den, 1 + e, seed), p), e, den, tik)
    assert chisto == isporcheno and sum(len(v) for v in chisto.values()) == 3 * (den + 1)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("den", [1, 3, 5])
@pytest.mark.parametrize("pole,plan", [({"otbor_po_itogu": {"min_sdelok": 2}}, [L, L, W, W, L, W]), ({"pauza_bumagi": 2}, [L, L, L, L, L, L])], ids=["otbor", "pauza"])
def test_chestnost_otbor_i_pauza_porcha_dnya_D_i_budushchego_ne_menyaet_reshenie(pole, plan, den, e, seed):
    import kontr_pr_k51 as T
    dni = H56.seriya({"AFLT": plan})
    p = T.pravila(maks_signalov=5, **pole)
    chisto = snimok(H56.baru(dni, p), e, den, ["AFLT"])
    isporcheno = snimok(H56.baru(porcha(dni, H56.D0 + den, 1 + e, seed), p), e, den, ["AFLT"])
    ozh = H.itog_ruchnoj([-2 * K.COMM if s == L else 1.0 for s in plan], 2) if "otbor_po_itogu" in pole else H.pauza_ruchnaya([True] * 6, 2)
    assert chisto == isporcheno and [b // H56.NB - H56.D0 for b, _, _ in chisto["AFLT"]] == [d for d in ozh if d <= den]


def test_chestnost_kontrol_porcha_proshlogo_dnya_menyaet_reshenie_otbora():
    import kontr_pr_k51 as T
    dni = H56.seriya({"AFLT": [L, W, L, L, L]})
    p = T.pravila(maks_signalov=5, otbor_po_itogu={"min_sdelok": 1})
    chisto = H56.dni_sdelok(H56.baru(dni, p), 0, "AFLT")
    assert chisto == [0, 2, 3, 4]
    raznye = sum(H56.dni_sdelok(H56.baru(porcha(dni, H56.D0, 1, seed), p), 0, "AFLT") != chisto for seed in SEEDS)
    assert raznye >= 1


def test_chestnost_kontrol_porcha_proshlogo_dnya_menyaet_ves_po_sigme():
    dni = H.seriya(PLAN_PS, TS.AMP)
    p = TS.p_("obratno", 3.0)
    chisto = snimok(H56.baru(dni, p), 0, 3, list(PLAN_PS))
    raznye = sum(snimok(H56.baru(porcha(dni, H56.D0, 1, seed), p), 0, 3, list(PLAN_PS)) != chisto for seed in SEEDS)
    assert raznye >= 1
