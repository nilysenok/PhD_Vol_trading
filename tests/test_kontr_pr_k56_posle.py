"""K56: `ves.posle` {ishod, dnej k, koef q} — вес сделок дня D × q, если k последних торговых дней стратегии до D все имели исход `ishod` (`ubytok`: сумма результатов после комиссии < 0; `pribyl`: > 0).
Дни без сделок пропускаются; день D в свой исход не входит; нулевой исход — ни убыток, ни прибыль. Известные ответы: `L` — день убытка (−2 · комиссия), `W` — день прибыли (цель на баре 1)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k51 as T
import kontr_pr_k56 as H

L, W = "L", "W"
ISH = {L: -1.0, W: 1.0}
TABLICA = [      # (ishod, k, q, план AFLT по дням, веса торговых дней)
    ("ubytok", 1, 0.5, [L, L, W, L, W, W], [1, .5, .5, 1, .5, 1]),
    ("ubytok", 2, 0.5, [L, L, W, L, W, W], [1, 1, .5, 1, 1, 1]),
    ("ubytok", 3, 0.25, [L, L, L, W, L, L], [1, 1, 1, .25, 1, 1]),
    ("pribyl", 1, 0.5, [W, L, W, W, L], [1, .5, 1, .5, .5]),
    ("pribyl", 2, 0.5, [W, W, L, W, W, W], [1, 1, .5, 1, 1, .5]),
    ("ubytok", 1, 0.5, [L, None, None, L, None, W], [1, .5, .5]),                 # дни без сделок пропускаются: торговые дни 0, 3, 5
    ("ubytok", 1, 2.0, [L, L, W], [1, 2, 2]),                                     # q > 1 допустимо: вес растёт
]


def p_(ishod, k, q, **kw):
    return H.p_ves({"mnozhitel": 1.0, "posle": {"ishod": ishod, "dnej": k, "koef": q}}, **{"maks_signalov": 5, **kw})


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("ishod,k,q,plan,ozh", TABLICA)
def test_ves_posle_izvestnye_otvety(ishod, k, q, plan, ozh, e):
    torg = [ISH[s] for s in plan if s]
    assert H.vesa_ruchnye_posle(torg, ishod, k, q) == [float(w) for w in ozh]          # контроль самого теста: независимый перебор «k предыдущих торговых дней»
    x = H.baru(H.seriya({"AFLT": plan}), p_(ishod, k, q))
    assert H.dni_sdelok(x, e, "AFLT") == [i for i, s in enumerate(plan) if s] and H.vesa(x, e, "AFLT") == [float(w) for w in ozh]


@pytest.mark.parametrize("e", [0, 1])
def test_posle_ne_menyaet_sdelki_a_tolko_ves_i_pokazateli(e):
    plan = [L, L, W, L, W, W]
    dni = H.seriya({"AFLT": plan})
    base, x = H.baru(dni, T.pravila()), H.baru(dni, p_("ubytok", 1, 0.5))
    sb, sx = H.stroki(base, e, "AFLT"), H.stroki(x, e, "AFLT")
    w = np.array([1, .5, .5, 1, .5, 1])
    assert sx[:, :2].tolist() == sb[:, :2].tolist() and np.allclose(sx[:, 2:], w[:, None] * sb[:, 2:], rtol=1e-12, atol=0)
    assert sb[:, 2].max() > 0.01 and (sb[:, 2] == 0).sum() == 3                                            # результат L до комиссии нулевой, W — положительный


@pytest.mark.parametrize("e", [0, 1])
def test_ishod_dnya_summa_po_bumagam_a_ves_vsem_sdelkam_dnya(e):
    """День 0: AFLT — прибыль, ALRS — убыток, сумма > 0; день 1: обе бумаги в убыток. `ubytok`: вес дня 1 = 1 (сумма дня 0 положительна); `pribyl`: вес дня 1 = q у обеих."""
    dni = H.seriya({"AFLT": [W, L], "ALRS": [L, L]})
    base = H.baru(dni, T.pravila())
    assert sum(float(r[2] - r[3]) for t in ("AFLT", "ALRS") for r in H.stroki(base, e, t)[:1]) > 0
    for ishod, ozh in (("ubytok", 1.0), ("pribyl", 0.5)):
        x = H.baru(dni, p_(ishod, 1, 0.5))
        assert H.vesa(x, e, "AFLT") == [1.0, ozh] and H.vesa(x, e, "ALRS") == [1.0, ozh]


@pytest.mark.parametrize("e", [0, 1])
def test_pribyl_odnoj_sdelki_pri_ubytochnoj_summe_dnya_ne_pribyl(e):
    """День 0: одна прибыльная сделка и 16 убыточных — сумма дня < 0, хотя сделка прибыльная: день убыточный (ubytok → вес дня 1 = q), не прибыльный."""
    plan = {t: [L, L] for t in H.BUMAGI}
    plan["AFLT"] = [W, L]
    dni = H.seriya(plan)
    base = H.baru(dni, T.pravila())
    s = sum(float(r[2] - r[3]) for t in H.BUMAGI for r in H.stroki(base, e, t)[:1])
    assert H.stroki(base, e, "AFLT")[0, 2] > 0 and s < 0
    for ishod, ozh in (("ubytok", 0.5), ("pribyl", 1.0)):
        x = H.baru(dni, p_(ishod, 1, 0.5, maks_signalov=17))
        assert all(H.vesa(x, e, t) == [1.0, ozh] for t in H.BUMAGI)


def pos_vhoda(x, i, t="AFLT"):
    return float(x[0][0][t][(H.D0 + i) * H.NB])


@pytest.mark.parametrize("ishod", ["ubytok", "pribyl"])
def test_nulevoj_ishod_ni_ubytok_ni_pribyl(ishod):
    """Комиссия 0: плоский день `L` даёт результат ровно 0 — после него вес дня 1 не меняется ни у `ubytok`, ни у `pribyl`."""
    x = H.baru(H.seriya({"AFLT": [L, W]}), p_(ishod, 1, 0.5), comm=0.0)
    assert float(x[1][0]["AFLT"][H.D0 * H.NB:(H.D0 + 1) * H.NB].sum()) == 0.0                 # исход дня 0 — ровно нуль
    assert [pos_vhoda(x, 0), pos_vhoda(x, 1)] == [1.0, 1.0]


@pytest.mark.parametrize("ishod,plan,ozh", [("ubytok", [L, L], 0.5), ("pribyl", [W, W], 0.5)])
def test_kontrol_pri_komissii_nul_vesa_menyayutsya_posle_nastoyashchego_ishoda(ishod, plan, ozh):
    """Контроль нулевого исхода: те же дни при комиссии 0 — `L` нулевой (вес 1, см. выше); `W` по-прежнему прибыль (вес q); `L` при комиссии > 0 — убыток (вес q)."""
    comm = 0.0 if ishod == "pribyl" else K.COMM
    x = H.baru(H.seriya({"AFLT": plan}), p_(ishod, 1, 0.5), comm=comm)
    assert [pos_vhoda(x, 0), pos_vhoda(x, 1)] == [1.0, ozh]


def test_pustaya_lenta_i_odin_torgovyj_den():
    x = H.baru(H.seriya({"AFLT": [None, None, None]}), p_("ubytok", 1, 0.5))
    assert all(len(H.stroki(x, e, t)) == 0 for e in (0, 1) for t in H.BUMAGI)
    assert H.vesa(H.baru(H.seriya({"AFLT": [None, L, None]}), p_("ubytok", 1, 0.5)), 0, "AFLT") == [1.0]
