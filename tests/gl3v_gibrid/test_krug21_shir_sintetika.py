"""Круг 21 (Z48, К24): слои Ог-ш и Ог-у (`pravila_shir.primenit_og` над `pravila_og.sloj_og`) на синтетике с известным ответом.
Десять бумаг, 300 торговых дат, tp — следующая сессия, ln S = ln Э⁰ (x = 0, τ = 0), на дату d* у части бумаг ln S поднят на 2: x > τ у них и только у них.
Хвост у одной бумаги из десяти — Ог срабатывает, Ог-ш нет (широта 0,1); у шести из десяти — Ог-ш срабатывает у шести и только у них; пять из десяти — порог нестрогий; хвост один день — Ог-у нет, два дня подряд — со второго;
доля — по бумагам, имеющим строку на d (4 строки из 10, 3 в хвосте — 0,75); граница бумаг — у первой строки бумаги предыдущей нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_og as OG, pravila_shir as SH

TK, ND, DSTAR = 10, 300, 280
DATES = pd.bdate_range("2018-01-02", periods=ND + 2)


def sint_og(spike: dict, drop: dict | None = None, tk: int = TK) -> dict:
    """Панель: бумага × дата (строки по бумаге и дате); `spike` {(бумага, номер даты): 2.0} — подъём ln S; `drop` {номер даты: [бумаги без строки]}. Возвращает аргументы слоя."""
    rows = [(t, j) for t in range(tk) for j in range(ND) if t not in (drop or {}).get(j, ())]
    tid = np.array([t for t, _ in rows])
    date = np.array([DATES[j] for _, j in rows], "datetime64[ns]")
    tp = np.array([DATES[j + 1] for _, j in rows], "datetime64[ns]")
    E0 = np.full(len(rows), 1e-4)
    lnS = np.log(E0) + np.array([spike.get((t, j), 0.0) for t, j in rows])
    return dict(date=date, tp=tp, rv=np.ones(len(rows)), tid=tid, E=E0.copy(), E0=E0.copy(), lnS=lnS, rows=rows)


def sloi(p: dict, usloviya=("sh",), sdvig: int = 0) -> tuple:
    """(исходный Ог, условный слой) на панели."""
    og = OG.sloj_og(p["date"], p["tp"], p["rv"], p["tid"], p["E"], p["E0"], p["lnS"], sdvig)
    return og, SH.primenit_og(og, p["date"], p["tp"], p["tid"], p["E"], p["E0"], usloviya)


def srabotal(p: dict, L: dict) -> set:
    """Множество (бумага, номер даты) строк, где слой сработал."""
    return {p["rows"][i] for i in np.flatnonzero(L["srab"])}


def test_hvost_u_odnoj_iz_desyati_og_srabatyvaet_og_sh_net():
    p = sint_og({(3, DSTAR): 2.0})
    og, sh = sloi(p)
    assert srabotal(p, og) == {(3, DSTAR)} and og["dln"][np.flatnonzero(og["srab"])[0]] > 0
    assert srabotal(p, sh) == set() and (sh["dln"] == 0).all()
    np.testing.assert_array_equal(sh["E"], p["E"])  # прогноз не меняется
    np.testing.assert_array_equal(sh["E0"], p["E0"])
    assert sh["shirina"][np.array([r == (3, DSTAR) for r in p["rows"]])][0] == pytest.approx(0.1)


def test_hvost_u_shesti_iz_desyati_og_sh_srabatyvaet_u_etih_shesti_i_tolko_u_nih():
    tail = {(t, DSTAR): 2.0 for t in range(6)}
    p = sint_og(tail)
    og, sh = sloi(p)
    assert srabotal(p, og) == set(tail) == srabotal(p, sh)
    np.testing.assert_array_equal(sh["dln"], og["dln"])  # поправка исходного слоя без изменений
    oc = np.array([r in tail for r in p["rows"]])
    np.testing.assert_allclose(sh["E"][oc], p["E"][oc] * np.exp(og["dln"][oc]))
    np.testing.assert_array_equal(sh["E"][~oc], p["E"][~oc])
    assert (sh["dln"][~oc] == 0).all()


@pytest.mark.parametrize("k, srab", [(4, False), (5, True), (6, True)])
def test_porog_shiriny_nestrogij_pyat_iz_desyati_srabatyvaet_chetyre_net(k, srab):
    p = sint_og({(t, DSTAR): 2.0 for t in range(k)})
    assert bool(srabotal(p, sloi(p)[1])) is srab


def test_shirina_po_bumagam_imeyushchim_stroku_na_d_a_ne_po_vsem():
    p = sint_og({(t, DSTAR): 2.0 for t in range(3)}, drop={DSTAR: [3, 4, 5, 6, 7, 8]})  # на d* строк 4, в хвосте 3
    og, sh = sloi(p)
    on = np.array([r[1] == DSTAR for r in p["rows"]])
    assert on.sum() == 4 and set(np.round(sh["shirina"][on], 12)) == {0.75}
    assert srabotal(p, sh) == {(t, DSTAR) for t in range(3)}


def test_og_u_hvost_odin_den_ne_srabatyvaet_dva_dnya_podryad_so_vtorogo():
    p = sint_og({(0, DSTAR): 2.0, (1, DSTAR - 1): 2.0, (1, DSTAR): 2.0})
    og, u = sloi(p, ("u",))
    assert srabotal(p, og) == {(0, DSTAR), (1, DSTAR - 1), (1, DSTAR)}
    assert srabotal(p, u) == {(1, DSTAR)}  # у бумаги 0 — один день; у бумаги 1 — второй день из двух
    assert (u["dln"][[r in {(0, DSTAR), (1, DSTAR - 1)} for r in p["rows"]]] == 0).all()


def test_og_u_i_og_sh_vmeste_oba_usloviya():
    tail = {(t, DSTAR): 2.0 for t in range(6)} | {(0, DSTAR - 1): 2.0}
    p = sint_og(tail)
    og, ush = sloi(p, ("sh",))
    _, both = sloi(p, ("sh", "u"))
    assert srabotal(p, ush) == {(t, DSTAR) for t in range(6)} and srabotal(p, both) == {(0, DSTAR)}  # устойчивость — только у бумаги 0; на DSTAR − 1 широта 0,1


def test_ustojchivost_granica_bumagi_pervaya_stroka_bumagi_bez_predyduschej():
    tid, date = np.array([0, 0, 1, 1, 1]), pd.bdate_range("2020-01-01", periods=5).to_numpy("datetime64[ns]")
    np.testing.assert_array_equal(SH.ustojchivost([1, 1, 1, 1, 0], tid, date), [False, True, False, True, False])
    np.testing.assert_array_equal(SH.ustojchivost([1, 0, 1, 1, 1], tid, date), [False, False, False, True, True])
    with pytest.raises(ValueError):
        SH.ustojchivost([1, 1], np.array([0, 0]), np.array(["2020-01-02", "2020-01-02"], "datetime64[ns]"))  # дата не возрастает


def test_neizvestnoe_uslovie_i_pustaya_shirina():
    p = sint_og({})
    og, sh = sloi(p)
    assert not og["srab"].any() and not sh["srab"].any() and (sh["shirina"] == 0).all() and sh["usl_sh"].sum() == 0
    with pytest.raises(ValueError):
        SH.primenit_og(og, p["date"], p["tp"], p["tid"], p["E"], p["E0"], ("x",))


def test_do_252_izvestnyh_dat_sloj_ne_dejstvuet_shirina_nol():
    p = sint_og({(t, 100): 2.0 for t in range(8)})  # хвост у 8 из 10, но дат известно ~100
    og, sh = sloi(p)
    assert not og["srab"].any() and (sh["shirina"] == 0).all()
