"""Круг 22 (Z49, К25): слои Ох-ш и Ох-н (`pravila_oh.sloj_oh` над `pravila_og.sloj_og`) на синтетике с известным ответом.
Десять бумаг, 300 торговых дат, tp — следующая сессия, ln H = ln Э⁰ (x = 0, τ = 0), на дату d* у части бумаг ln H поднят на 2 (x > τ у них и только у них); деревья (`f_lgbm`, `f_xgb`) — равномерный шум 1e-4…1,1e-4, насыщение — значение 1e-3 (выше любого прошлого).
Ох-ш: хвост у шести из десяти — срабатывает у шести и только у них, у одной — нет, пять из десяти — срабатывает (нестрого), доля по бумагам, имеющим строку на d. Ох-н: срабатывает, только когда x > τ и ОБА дерева не ниже своего 99-го процентиля собственных прошлых прогнозов бумаги;
до 252 прошлых строк бумаги не срабатывает; равенство процентилю — «не ниже»; объединение условий (ИЛИ); процентиль равен `numpy.quantile`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_og as OG, pravila_oh as OH, pravila_shir as SH

TK, ND, DSTAR = 10, 300, 280
DATES = pd.bdate_range("2018-01-02", periods=ND + 2)


def sint_oh(spike: dict, sat: dict | None = None, drop: dict | None = None, ot: dict | None = None, tk: int = TK) -> dict:
    """Панель бумага × дата (строки по бумаге и дате). `spike` {(бумага, номер даты): 2.0} — подъём ln H; `sat` {(бумага, номер даты): "both" | "lgbm" | "xgb"} — какое дерево насыщено (значение 1e-3), остальные деревья на дату d* — 1e-4 (ниже процентиля);
    `drop` {номер даты: [бумаги без строки]}; `ot` {бумага: первая дата бумаги} — строки бумаги раньше этой даты не существуют."""
    rows = [(t, j) for t in range(tk) for j in range(ND) if t not in (drop or {}).get(j, ()) and j >= (ot or {}).get(t, 0)]
    tid = np.array([t for t, _ in rows])
    date = np.array([DATES[j] for _, j in rows], "datetime64[ns]")
    tp = np.array([DATES[j + 1] for _, j in rows], "datetime64[ns]")
    E0 = np.full(len(rows), 1e-4)
    u = np.random.default_rng(1).uniform(0.0, 1.0, (2, tk, ND))
    tr = [np.array([1e-4 * (1 + 0.1 * u[k, t, j]) if j != DSTAR else 1e-4 for t, j in rows]) for k in (0, 1)]
    for (t, j), v in (sat or {}).items():
        i = rows.index((t, j))
        for k, nm in enumerate(("lgbm", "xgb")):
            if v in ("both", nm):
                tr[k][i] = 1e-3
    lnH = np.log(E0) + np.array([spike.get((t, j), 0.0) for t, j in rows])
    return dict(date=date, tp=tp, rv=np.ones(len(rows)), tid=tid, E=E0.copy(), E0=E0.copy(), lnH=lnH, f_lgbm=tr[0], f_xgb=tr[1], rows=rows)


def sloj(p: dict, usloviya=("sh",), sdvig: int = 0) -> dict:
    return OH.sloj_oh(p["date"], p["tp"], p["rv"], p["tid"], p["E"], p["E0"], p["lnH"], p["f_lgbm"], p["f_xgb"], usloviya, sdvig)


def srabotal(p: dict, L: dict) -> set:
    """Множество (бумага, номер даты) строк, где слой сработал."""
    return {p["rows"][i] for i in np.flatnonzero(L["srab"])}


def test_ox_sh_hvost_u_shesti_iz_desyati_srabatyvaet_u_etih_shesti_i_tolko_u_nih():
    tail = {(t, DSTAR): 2.0 for t in range(6)}
    p = sint_oh(tail)
    L, og = sloj(p), OG.sloj_og(p["date"], p["tp"], p["rv"], p["tid"], p["E"], p["E0"], p["lnH"])
    assert srabotal(p, L) == set(tail)
    oc = np.array([r in tail for r in p["rows"]])
    np.testing.assert_array_equal(L["dln"], np.where(oc, og["dln"], 0.0))  # поправка исходного слоя без изменений
    assert (L["dln"][oc] > 0).all() and (L["dln"][~oc] == 0).all()
    np.testing.assert_allclose(L["E"][oc], p["E"][oc] * np.exp(og["dln"][oc]))
    np.testing.assert_array_equal(L["E"][~oc], p["E"][~oc])


def test_ox_sh_hvost_u_odnoj_iz_desyati_ne_srabatyvaet_a_bez_usloviya_srabatyvaet():
    p = sint_oh({(3, DSTAR): 2.0})
    assert srabotal(p, sloj(p)) == set() and (sloj(p)["dln"] == 0).all()
    np.testing.assert_array_equal(sloj(p)["E"], p["E"])  # прогноз не меняется
    assert srabotal(p, sloj(p, ())) == {(3, DSTAR)}  # без условия — срабатывает


@pytest.mark.parametrize("k, srab", [(4, False), (5, True), (6, True)])
def test_porog_shiriny_nestrogij_pyat_iz_desyati_srabatyvaet_chetyre_net(k, srab):
    p = sint_oh({(t, DSTAR): 2.0 for t in range(k)})
    assert bool(srabotal(p, sloj(p))) is srab


def test_shirina_po_bumagam_imeyushchim_stroku_na_d():
    p = sint_oh({(t, DSTAR): 2.0 for t in range(3)}, drop={DSTAR: [3, 4, 5, 6, 7, 8]})  # на d* строк 4, в хвосте 3
    L = sloj(p)
    on = np.array([r[1] == DSTAR for r in p["rows"]])
    assert on.sum() == 4 and set(np.round(L["shirina"][on], 12)) == {0.75} and srabotal(p, L) == {(t, DSTAR) for t in range(3)}


def test_ox_sh_ravno_pravilu_kruga_21_pri_tom_zhe_ryade_i_kontrol_sdvigaet_ryad_h():
    p = sint_oh({(t, DSTAR): 2.0 for t in range(6)})
    for sd in (0, OG.SDVIG_KONTROL):
        og = OG.sloj_og(p["date"], p["tp"], p["rv"], p["tid"], p["E"], p["E0"], p["lnH"], sd)
        ref = SH.primenit_og(og, p["date"], p["tp"], p["tid"], p["E"], p["E0"], ("sh",))
        L = sloj(p, ("sh",), sd)
        np.testing.assert_array_equal(L["dln"], ref["dln"])
        np.testing.assert_array_equal(L["shirina"], ref["shirina"])
    assert np.abs(sloj(p, ("sh",), OG.SDVIG_KONTROL)["x"] - sloj(p)["x"]).max() > 0  # контроль — другой ряд x


def test_ox_n_srabatyvaet_tolko_pri_nasyshchenii_oboih_derevyev_i_hvoste_x():
    p = sint_oh({(3, DSTAR): 2.0}, sat={(3, DSTAR): "both"})
    L = sloj(p, ("n",))
    assert srabotal(p, L) == {(3, DSTAR)} and L["nas"][p["rows"].index((3, DSTAR))] and L["shirina"].max() == pytest.approx(0.1)  # широта у Ох-ш 0,1 — он не срабатывает
    assert srabotal(p, sloj(p, ("sh",))) == set()
    for odno in ("lgbm", "xgb"):  # только одно дерево насыщено
        q = sint_oh({(3, DSTAR): 2.0}, sat={(3, DSTAR): odno})
        assert srabotal(q, sloj(q, ("n",))) == set() and not sloj(q, ("n",))["nas"].any()
    q = sint_oh({}, sat={(3, DSTAR): "both"})  # насыщение без хвоста x
    assert sloj(q, ("n",))["nas"][q["rows"].index((3, DSTAR))] and srabotal(q, sloj(q, ("n",))) == set()
    q = sint_oh({(3, DSTAR): 2.0})  # хвост без насыщения
    assert srabotal(q, sloj(q, ("n",))) == set() and srabotal(q, sloj(q, ())) == {(3, DSTAR)}


def test_ox_n_do_252_proshlyh_strok_bumagi_ne_srabatyvaet_a_s_252_srabatyvaet():
    spike = {(t, DSTAR): 2.0 for t in (7, 8, 9)}
    p = sint_oh(spike, sat={(t, DSTAR): "both" for t in (7, 8, 9)}, ot={9: 100, 8: 20, 7: DSTAR - 252})  # прошлых строк на d*: у 9 — 180, у 8 — 260, у 7 — ровно 252
    assert srabotal(p, sloj(p, ("n",))) == {(7, DSTAR), (8, DSTAR)}
    pr = OH.protsentil_proshlyj(p["f_lgbm"], p["tid"])
    for t in (7, 8, 9):
        ix = np.flatnonzero(p["tid"] == t)
        assert np.isnan(pr[ix[:252]]).all() and np.isfinite(pr[ix[252:]]).all() if len(ix) > 252 else np.isnan(pr[ix]).all()


def test_protsentil_ravsn_numpy_quantile_po_proshlym_strokam_bumagi():
    x = np.random.default_rng(5).lognormal(size=700)
    pr = OH.protsentil_proshlyj(x, np.zeros(700, int))
    assert np.isnan(pr[:252]).all()
    for k in (252, 253, 400, 699):
        np.testing.assert_allclose(pr[k], np.quantile(x[:k], 0.99), rtol=1e-14)  # строки строго раньше k, сама строка не входит
    t = np.r_[np.zeros(300, int), np.ones(300, int)]
    two = OH.protsentil_proshlyj(np.r_[x[:300], 5 * x[:300]], t)
    np.testing.assert_allclose(two[300 + 299], np.quantile(5 * x[:299], 0.99), rtol=1e-14)  # у второй бумаги — свои прошлые прогнозы


def test_ravenstvo_protsentilyu_schitaetsya_nasyshcheniem():
    p = sint_oh({(3, DSTAR): 2.0})
    i = p["rows"].index((3, DSTAR))
    pr = OH.protsentil_proshlyj(p["f_lgbm"], p["tid"])[i], OH.protsentil_proshlyj(p["f_xgb"], p["tid"])[i]
    p["f_lgbm"][i], p["f_xgb"][i] = pr  # ровно на процентиле
    assert srabotal(p, sloj(p, ("n",))) == {(3, DSTAR)}
    p["f_lgbm"][i] = np.nextafter(pr[0], 0.0)  # чуть ниже
    assert srabotal(p, sloj(p, ("n",))) == set()


def test_ob_usloviya_objedinenie_ili_a_ne_peresechenie():
    tail = {(t, DSTAR): 2.0 for t in range(6)} | {(8, DSTAR + 5): 2.0}  # на d* широта 0,6 (деревья не насыщены), через пять дат хвост у одной бумаги и деревья насыщены
    p = sint_oh(tail, sat={(8, DSTAR + 5): "both"})
    sh, n, both = (srabotal(p, sloj(p, u)) for u in (("sh",), ("n",), ("sh", "n")))
    assert sh == {(t, DSTAR) for t in range(6)} and n == {(8, DSTAR + 5)} and both == sh | n and both != sh & n


def test_neizvestnoe_uslovie_pustoj_ryad_i_poryadok_strok():
    p = sint_oh({})
    assert not sloj(p)["srab"].any() and (sloj(p)["shirina"] == 0).all() and not sloj(p, ("n",))["srab"].any()
    with pytest.raises(ValueError):
        sloj(p, ("x",))
    with pytest.raises(ValueError):
        OH.ln_h(pd.DataFrame({"f_harj": [1.0, 0.0]}), 5)  # нулевой H


def test_kvantil_otsortirovannyj_sovpadaet_s_numpy_na_raznyh_dlinah_i_urovnyah():
    rng = np.random.default_rng(9)
    for n in (1, 2, 3, 10, 252, 253, 1000):
        s = np.sort(rng.normal(size=n))
        for q in (0.0, 0.5, 0.95, 0.99, 1.0):
            np.testing.assert_allclose(OH.kvantil_otsortirovannyj(list(s), q), np.quantile(s, q), rtol=1e-14, atol=1e-14)
