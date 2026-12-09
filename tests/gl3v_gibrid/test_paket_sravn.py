"""Пакет Z26: сравнение цепочек С и Г7д. Попарный тест С против Г7д на синтетике с известным ответом (лучший ряд — плюс и малое p, равные ряды — p = 1, обратная пара — p ≈ 1; сумма d_t = разность М17),
мутация «знак наоборот» ловится; число бумаг, где С лучше (17 / 0 / ничья); разности по годам суммируются в разность М17; сопряжение строк Г7д и С; на настоящих рядах — число бумаг и разность М17
из файлов рядов кругов 13 и 15 против записанной таблицы (если она есть)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import metr, paket_sravn as SR
from tests.gl3v_gibrid.test_paket import panel17
from tests.gl3v_gibrid.test_paket_s import REPO, ryad

GOR = (1, 5, 22)


def sreza(sg: float, ss: float, seed: int = 5) -> dict:
    """Срезы синтетики: 17 бумаг, 02.01.2017 – 02.02.2026; f_gib (Г7д) = rv·exp(sg·ε), f_s (С) = rv·exp(ss·ε') — шум меньше, ряд лучше."""
    M = panel17(pd.bdate_range("2017-01-02", "2026-02-02"), {"f_gib": sg, "f_s": ss}, seed=seed)
    full = M[M["date"] <= "2025-12-31"].reset_index(drop=True)
    t19 = M[(M["date"] >= "2018-11-01") & (M["date"] <= "2019-12-31")].reset_index(drop=True)
    return {(p, h): x for h in GOR for p, x in (("full", full), ("T2019", t19), ("full2026", M))}


def qlike_m17(P: pd.DataFrame, col: str, y0=0, y1=9999) -> float:
    P = P[(P["date"].dt.year >= y0) & (P["date"].dt.year <= y1)]
    r = P["rv"] / P[col]
    return float((r - np.log(r) - 1).groupby(P["ticker"]).mean().mean())


@pytest.fixture(scope="module")
def tab_s_luchshe():
    return SR.tablica(sreza(0.6, 0.1))


def test_s_luchshe_izvestnyj_otvet_raznost_chisla_i_p(tab_s_luchshe):
    t, D = tab_s_luchshe, sreza(0.6, 0.1)
    for h in GOR:
        r = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
        assert r["raznost"] == pytest.approx(qlike_m17(D[("full", h)], "f_s") - qlike_m17(D[("full", h)], "f_gib"), abs=1e-12) and r["raznost"] < 0  # минус — С лучше
        c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
        assert (c["chislo_s_luchshe"], c["chislo_ravno"], c["chislo_s_huzhe"]) == (17, 0, 0)
        p = t[(t["razdel"] == "poparno_s_g7d") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
        assert p["mean_d"] > 0 and p["dm"] > 0 and p["p1"] < 1e-6 and p["p2"] == pytest.approx(2 * p["p1"], rel=1e-9) and p["p2_hln"] < 1e-6
        assert p["mean_d"] * p["T"] == pytest.approx(-p["raznost"], rel=1e-9)  # сумма d_t = М17(Г7д) − М17(С)
        assert p["p2_holm3h"] >= p["p2"] and p["p2_hln_holm3h"] >= p["p2_hln"]


def test_ravnye_ryady_chislo_ravno_i_p_edinica():
    t = SR.tablica(sreza(0.3, 0.3).copy() | {} if False else {k: v.assign(f_s=v["f_gib"]) for k, v in sreza(0.3, 0.3).items()})
    c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025")]
    assert (c["chislo_ravno"] == 17).all() and (c["chislo_s_luchshe"] == 0).all() and (c["chislo_s_huzhe"] == 0).all()
    p = t[(t["razdel"] == "poparno_s_g7d") & (t["period"] == "2017–2025")]
    assert (p["p2"] == 1.0).all() and (p["mean_d"] == 0.0).all() and (p["raznost"] == 0.0).all()


def test_s_huzhe_znak_obratnyj():
    t = SR.tablica(sreza(0.1, 0.6))  # С хуже
    p = t[(t["razdel"] == "poparno_s_g7d") & (t["period"] == "2017–2025")]
    assert (p["mean_d"] < 0).all() and (p["p1"] > 0.99).all() and (p["raznost"] > 0).all()
    c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025")]
    assert (c["chislo_s_huzhe"] == 17).all()


def test_mutaciya_znak_poparnogo_testa_naoborot_lovitsya(monkeypatch):
    """Подмена `d_t` на ряд с обратным знаком: свойство «С лучше → mean_d > 0, p одностороннее мало» перестаёт выполняться."""
    D = sreza(0.6, 0.1)

    def verno() -> bool:
        p = [r for r in SR.poparno(D) if r["period"] == "2017–2025" and r["h"] == 1][0]
        return bool(p["mean_d"] > 0 and p["p1"] < 0.01)

    assert verno()
    orig = metr.d_t
    monkeypatch.setattr(SR.metr, "d_t", lambda P, a, b, god=(2017, 2025), *k, **w: orig(P, b, a, god, *k, **w))  # мутация: аргументы переставлены
    assert not verno()


def test_po_godam_summa_vklada_raznosti_ravna_raznosti_m17(tab_s_luchshe):
    t = tab_s_luchshe
    for h in GOR:
        y = t[(t["razdel"] == "po_godam") & (t["period"] == "2017–2025") & (t["h"] == h)]
        r = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)]["raznost"].iloc[0]
        assert len(y) == 9 and y["vklad_raznost"].sum() == pytest.approx(r, abs=1e-12)
        assert t[(t["razdel"] == "po_godam") & (t["period"].str.startswith("05.01")) & (t["h"] == h)]["klyuch"].tolist() == ["2026"]


def test_soedinit_otkaz_pri_raznyh_klyuchah_i_rv():
    D = sreza(0.3, 0.3)
    Ds = {k: v.assign(f_gib=v["f_s"]) for k, v in D.items()}
    Dg = {k: v.drop(columns="f_s") for k, v in D.items()}
    assert SR.soedinit(Dg, Ds)[("full", 1)]["f_s"].notna().all()
    bad = {k: v.assign(rv=v["rv"] * 1.01) for k, v in Ds.items()}
    with pytest.raises(ValueError):
        SR.soedinit(Dg, bad)
    short = {k: v.iloc[:-1] for k, v in Ds.items()}
    with pytest.raises(ValueError):
        SR.soedinit(Dg, short)


# ---- настоящие ряды ---------------------------------------------------------------------------------------------------------------------------
TABL = REPO / "docs/plany/gibrid/paket/SRAVNENIE_G7d_S.csv"


@pytest.mark.skipif(not TABL.exists() or not (REPO / "data/regen/gl3v_gibrid/krug_15/S_full_h1.parquet").exists(), reason="нет таблицы сравнения или рядов в копии")
def test_chislo_bumag_i_raznost_iz_faylov_ryadov_sovpadayut_s_tablicej():
    t = pd.read_csv(TABL)
    for h in GOR:
        g, s = ryad("G7d", "full", h), ryad("S", "full", h)
        qg = (g["rv"] / g["f"]).pipe(lambda r: r - np.log(r) - 1).groupby(g["ticker"]).mean()
        qs = (s["rv"] / s["f"]).pipe(lambda r: r - np.log(r) - 1).groupby(s["ticker"]).mean()
        c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
        assert int(c["chislo_s_luchshe"]) == int((qs < qg).sum()) and int(c["chislo_s_huzhe"]) == int((qs > qg).sum())
        r = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
        assert r["raznost"] == pytest.approx(float(qs.mean() - qg.mean()), abs=1e-12)
