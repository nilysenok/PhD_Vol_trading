"""Круг 19, часть В (Z40, К22): записанные таблицы согласованы между собой и с условием задания. Г18д — шесть чисел круга 18; приращения `SLOI_V` = разности `REZ_V`; сумма вкладов слоя по годам (`PO_GODAM_V`) = приращение М17 full;
шкала исходных слоёв Пс, Ос приведена так, что сумма по годам = приращение full их таблиц; Г19в при «принят никто» = Г18д; реестр открытий нарастает на единицу и содержит каждое число слоёв и контролей на full и т2019; ширина строки `--tablicy` ≤ 80."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug19_v as K, krug19_v_tabl as T

OUT = T.OUT_T
G18D = {("full", 1): 0.291950, ("full", 5): 0.562470, ("full", 22): 0.736664, ("T2019", 1): 0.225328, ("T2019", 5): 0.332797, ("T2019", 22): 0.395381}
SLOI = ("G19v_pso", "G19v_oso", "G19v_obo")


@pytest.fixture(scope="module")
def rez():
    return pd.read_csv(OUT / "REZ_V.csv")


def m(r, imya, h, per):
    return float(r[(r["pravilo"] == imya) & (r["h"] == h) & (r["period"] == per)]["m17"].iloc[0])


def test_g18d_shest_chisel_kruga_18(rez):
    for (per, h), v in G18D.items():
        assert m(rez, "G18d", h, per) == pytest.approx(v, abs=5e-7)


def test_sloi_prirashcheniya_ravny_raznostyam_rez(rez):
    s = pd.read_csv(OUT / "SLOI_V.csv")
    s = s[s["ryad"].isin(SLOI + tuple(x + "_k" for x in SLOI) + ("G19v",))]
    assert len(s) == 3 * 3 * 3 * 2 + 9
    for r in s.itertuples():
        assert r.prirashchenie == pytest.approx(m(rez, r.ryad, r.h, r.period) - m(rez, "G18d", r.h, r.period), abs=1e-12)


def test_g19v_ravno_g18d_esli_nikto_ne_prinyat(rez):
    s = pd.read_csv(OUT / "SLOI_V.csv")
    pr = s[s["prinyat"].isin(["принят", "не принят"])]
    if (pr["prinyat"] == "принят").any():
        pytest.skip("принят слой — Г19в ≠ Г18д")
    for h in (1, 5, 22):
        for per in ("full", "T2019", "full_bez2022"):
            assert m(rez, "G19v", h, per) == m(rez, "G18d", h, per)


def test_summa_vkladov_po_godam_ravna_prirashcheniyu_full(rez):
    g = pd.read_csv(OUT / "PO_GODAM_V.csv")
    for L in ("pso", "oso", "obo"):
        for h in (1, 5, 22):
            assert g[g["h"] == h][f"vklad_full_{L}"].sum() == pytest.approx(m(rez, f"G19v_{L}", h, "full") - m(rez, "G18d", h, "full"), abs=1e-12)


def test_ish_shkala_summa_po_godam_ravna_prirashcheniyu_full_ishodnogo_sloya():
    g = pd.read_csv(OUT / "PO_GODAM_V.csv")
    reg = T.REG_DIR
    for L, kr, ryad, osn in (("pso", "krug_12", "G12_Ps", "G7p"), ("oso", "krug_14", "G14_Os", "G7d")):
        r = pd.read_csv(reg / kr / "REZ.csv").query("period == 'full'")
        for h in (1, 5, 22):
            q = r[r["h"] == h].set_index("pravilo")["m17"]
            assert g[g["h"] == h][f"ish_{L}_vklad_full"].sum() == pytest.approx(q[ryad] - q[osn], abs=1e-12)


def test_yachejki_mnozhitel_otn_i_ish_sootvetstvuyut_panelyam():
    y = pd.read_csv(OUT / "YACHEJKI_V.csv")
    assert set(y["sloj"]) == {"Псо", "Осо", "Обо"} and set(y["yach"]) == {0, 1, 2, 3}
    x = y[(y["god"] == 0) & (y["yach"] == 0)]
    assert (x["n_yachejki"] > 0).all() and (x["m_otn_min"] <= x["m_otn_sred"]).all() and (x["m_otn_sred"] <= x["m_otn_max"]).all()
    o = y[(y["sloj"] == "Осо") & (y["god"] == 2017) & (y["yach"] == 0)]
    assert (o["m_otn_sred"] == 1.0).all() and (o["m_ish_sred"] == 1.0).all()  # до 252 известных дат множитель Ос — 1 (и у исходного слоя)


def test_reestr_otkrytij_nakopitelnyj_i_pokryvaet_chisla(rez):
    p, o = pd.read_csv(OUT / "POPYTKI_k19v.csv"), pd.read_csv(OUT / "OTKRYTIYA_k19v.csv")
    ot = o[o["period"].isin(["full", "T2019"])]
    osn = ot[~ot["pravilo"].str.endswith("_urez_pul")]
    assert len(osn) == 3 * 2 * 3 * 2 and len(ot) == len(osn) + 9  # три слоя и три контроля × три горизонта × full, т2019; плюс три слоя × три горизонта на пуле 2026 (срез 2017–2025 помечен full, справочно)
    assert (np.diff(o["nakop_chisla_full"] + o["nakop_chisla_T2019"]) == 1).all() and (o["krug"] == 19).all()
    for r in p[p["period"].isin(["full", "T2019"]) & ~p["pravilo"].str.endswith("_urez_pul")].itertuples():
        assert r.m17 == pytest.approx(m(rez, r.pravilo, r.gorizont, r.period), abs=1e-15)
        assert "отбор по full и тесту 2019 на уровне семейств" in r.pometka
    assert set(p["kartochka"]) == {"K22V"}


def test_aliasy_vtoroj_prohod_i_otkaz_pri_nesovpadenii_strok():
    P = pd.DataFrame(dict(ticker=["A", "B"], date=pd.to_datetime(["2020-01-02"] * 2), f_G18d=[1.0, 2.0], f_G19v_pso=[1.5, 2.5]))
    P2 = P.assign(f_G19v=[9.0, 8.0])
    K.aliasy(P, ("Pso", "Oso"), P2)
    assert (P["f_G19v"] == [9.0, 8.0]).all()
    with pytest.raises(ValueError):
        K.aliasy(P, ("Pso", "Oso"), P2.assign(ticker=["B", "A"]))
    K.aliasy(P, (), None)
    assert (P["f_G19v"] == P["f_G18d"]).all()


def test_shest_chisel_pechat_ne_shire_80():
    s = T.shest_chisel(OUT)
    assert max(len(x) for x in s.split("\n")) <= 80 and "G19v:" in s
